"""Transactional storage shared by the local SQLite and PostgreSQL deployments."""
import hashlib
import json
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import (JSON, BigInteger, Boolean, Column, Float, Integer, MetaData,
                        String, Table, create_engine, insert, select)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .data import EVENTS, SENSORS, STEP, clean_sensors
from .features import HISTORY, WINDOW, window_features
from .model import explain, predict

meta = MetaData()
streams = Table("streams", meta,
                Column("id", String, primary_key=True), Column("well", String, nullable=False),
                Column("model", String, nullable=False), Column("threshold", Float, nullable=False),
                Column("last_ts", BigInteger),
                Column("active", Boolean, nullable=False), Column("history", JSON, nullable=False))
readings = Table("readings", meta,
                 Column("stream", String, primary_key=True), Column("ts", BigInteger, primary_key=True),
                 Column("sensors", JSON, nullable=False), Column("status", String, nullable=False),
                 Column("score", Float), Column("event", Integer))
alerts = Table("alerts", meta,
               Column("stream", String, primary_key=True), Column("ts", BigInteger, primary_key=True),
               Column("event", Integer, nullable=False), Column("score", Float, nullable=False),
               Column("threshold", Float, nullable=False), Column("reason", String, nullable=False),
               Column("attribution", JSON, nullable=False))
batches = Table("batches", meta,
                Column("stream", String, primary_key=True), Column("batch", String, primary_key=True),
                Column("digest", String, nullable=False), Column("response", JSON, nullable=False))


class Conflict(Exception):
    pass


def database(url):
    engine = create_engine(url, connect_args={"timeout": 30} if url.startswith("sqlite") else {})
    meta.create_all(engine)
    return engine


@contextmanager
def transaction(engine):
    with engine.begin() as conn:
        if conn.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        yield conn


def analyze(bundle, history, rows, active):
    previous_bucket = history[-1]["ts"] // STEP if history else None
    sampled = []
    for row in rows:
        bucket = row["ts"] // STEP
        if bucket != previous_bucket:
            sampled.append(row)
            previous_bucket = bucket
    combined = history + sampled
    outputs, incidents = [], []
    predicted = {}
    if sampled:
        frame = pd.DataFrame([r["sensors"] for r in combined],
                             index=[r["ts"] for r in combined], columns=SENSORS, dtype=float)
        frame = clean_sensors(frame)
        x = window_features(frame, local=bundle.get('local', False))
        x = x.loc[x.index >= sampled[0]["ts"]].astype("float32")
        if len(x):
            scores, classes = predict(bundle, x)
            predicted = dict(zip(x.index, zip(scores.tolist(), classes.tolist())))
    sampled_times = {row["ts"] for row in sampled}
    for row in rows:
        ts = row["ts"]
        status, score, event = "between_samples", None, None
        if ts in sampled_times:
            status = "warming_up"
            if ts in predicted:
                score, candidate = predicted[ts]
                hot = score >= bundle["threshold"]
                event = candidate if hot else 0
                status = "alert_active" if hot else "normal"
                if hot and not active:
                    status = "alert_open"
                    recent = frame.loc[:ts].tail(WINDOW)
                    details = explain(bundle, x.loc[[ts]], candidate, recent)
                    reason = (f"Anomaly score {score:.4f} reached the validation threshold "
                              f"{bundle['threshold']:.4f}. {details['reason']}")
                    incidents.append(dict(ts=ts, event=candidate, event_name=EVENTS[candidate],
                                          score=score, threshold=bundle["threshold"],
                                          reason=reason, attribution=details))
                active = hot
            else:
                active = False
        outputs.append(dict(ts=ts, sensors=row["sensors"], status=status, score=score, event=event))
    return outputs, incidents, combined[-HISTORY:], active


def ingest(engine, bundle, model_id, stream, batch, well, rows):
    digest = hashlib.sha256(json.dumps([well, rows], sort_keys=True, allow_nan=False).encode()).hexdigest()
    with transaction(engine) as conn:
        create = pg_insert if conn.dialect.name == "postgresql" else sqlite_insert
        conn.execute(create(streams).values(id=stream, well=well, model=model_id, threshold=bundle["threshold"], history=[],
                                           active=False).on_conflict_do_nothing(index_elements=["id"]))
        state = conn.execute(select(streams).where(streams.c.id == stream)
                             .with_for_update()).mappings().one()
        old = conn.execute(select(batches).where(batches.c.stream == stream,
                                                 batches.c.batch == batch)).mappings().one_or_none()
        if old:
            if old["digest"] != digest:
                raise Conflict("That batch ID already has different readings.")
            return old["response"]
        if state["well"] != well or state["model"] != model_id:
            raise Conflict("This stream belongs to another well or model version. Start a new stream.")
        if state["last_ts"] is not None and rows[0]["ts"] <= state["last_ts"]:
            raise Conflict("New timestamps must follow the latest reading in this stream.")
        out, incidents, history, active = analyze(bundle, state["history"], rows, state["active"])
        conn.execute(insert(readings), [dict(stream=stream, **r) for r in out])
        if incidents:
            conn.execute(insert(alerts), [dict(stream=stream, **{k: a[k] for k in
                ("ts", "event", "score", "threshold", "reason", "attribution")}) for a in incidents])
        response = dict(stream=stream, well=well, received=len(rows), model=model_id,
                        predictions=[{k: r[k] for k in ("ts", "status", "score", "event")}
                                     for r in out if r["score"] is not None], alerts=incidents)
        conn.execute(streams.update().where(streams.c.id == stream).values(
            last_ts=rows[-1]["ts"], history=history, active=active))
        conn.execute(insert(batches).values(stream=stream, batch=batch, digest=digest, response=response))
        return response
