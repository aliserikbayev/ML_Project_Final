import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException, Path as ApiPath
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from sqlalchemy import select

from .data import ARTIFACTS, SENSORS
from .service import Conflict, alerts, database, ingest, streams

Identifier = Annotated[str, ApiPath(pattern=r"^[A-Za-z0-9_-]{1,80}$")]


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ts: int = Field(ge=0, le=253402300799, strict=True, description="UTC Unix seconds")
    sensors: dict[str, FiniteFloat | None]

    @model_validator(mode="after")
    def known_sensors(self):
        if set(self.sensors) - set(SENSORS):
            raise ValueError(f"Supported sensors: {', '.join(SENSORS)}")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    well: str = Field(min_length=1, max_length=80)
    readings: list[Reading] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def chronological(self):
        if any(b.ts <= a.ts for a, b in zip(self.readings, self.readings[1:])):
            raise ValueError("Timestamps in a batch must be strictly increasing.")
        return self


def create_app(model_path=None, db_url=None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(model_path or os.getenv("MODEL_PATH", ARTIFACTS / "model.joblib"))
        with path.open("rb") as f:
            app.state.model_id = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            app.state.bundle = joblib.load(f)
        app.state.engine = database(db_url or os.getenv("DATABASE_URL", "sqlite:///monitor.db"))
        try:
            yield
        finally:
            app.state.engine.dispose()

    app = FastAPI(title="Oil well monitoring", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"model": app.state.model_id, "status": "ready"}

    @app.post("/streams/{stream}/batches/{batch}")
    def add_batch(stream: Identifier, batch: Identifier, payload: Batch):
        try:
            return ingest(app.state.engine, app.state.bundle, app.state.model_id, stream, batch,
                          payload.well, [r.model_dump() for r in payload.readings])
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/streams/{stream}/alerts")
    def history(stream: Identifier, after: int = -1):
        with app.state.engine.connect() as conn:
            if conn.execute(select(streams.c.id).where(streams.c.id == stream)).first() is None:
                raise HTTPException(404, "Stream does not exist")
            query = select(alerts).where(alerts.c.stream == stream, alerts.c.ts > after)
            return [dict(r) for r in conn.execute(query.order_by(alerts.c.ts).limit(200)).mappings()]

    return app


app = create_app()
