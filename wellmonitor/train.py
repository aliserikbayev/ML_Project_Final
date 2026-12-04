"""Fit on training wells, select the threshold on validation, evaluate test wells once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, classification_report, precision_recall_curve

from .data import ARTIFACTS, EVENTS, PIN, STEP, manifest, read_record
from .features import window_features
from .model import predict


def labels(raw):
    return raw.where(raw < 100, raw - 100)


def collect(records):
    xs, ys = [], []
    for record in records:
        frame = read_record(record)
        x = window_features(frame)
        y = labels(frame["class"].reindex(x.index))
        keep = y.isin(EVENTS)
        xs.append(x.loc[keep])
        ys.append(y.loc[keep].astype(int))
    return pd.concat(xs, ignore_index=True), pd.concat(ys, ignore_index=True)


def fit(train, validation):
    x, y = collect(train)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    data = imputer.fit_transform(x)
    normal = data[y == 0]
    detector = IsolationForest(n_estimators=100, random_state=42).fit(normal)
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                    class_weight="balanced_subsample", random_state=42)
    forest.fit(data[y != 0], y[y != 0])
    bundle = dict(detector=detector, classifier=forest, imputer=imputer,
                  reference=np.median(normal, axis=0), source_commit=PIN)
    xv, yv = collect(validation)
    scores, _ = predict(bundle, xv)
    precision, recall, thresholds = precision_recall_curve(yv != 0, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    bundle["threshold"] = float(thresholds[np.argmax(f1)])
    return bundle


def evaluate(bundle, test):
    actual, predicted, anomaly_scores = [], [], []
    timing = []
    false_alarms = normal_seconds = 0
    for row in test:
        frame = read_record(row)
        x = window_features(frame)
        scores, suggested = predict(bundle, x)
        y = labels(frame["class"].loc[x.index])
        hot = pd.Series(scores >= bundle["threshold"], index=x.index)
        known = y.isin(EVENTS)
        actual.extend(y[known].astype(int))
        predicted.extend(np.where(hot, suggested, 0)[known])
        anomaly_scores.extend(scores[known])
        flags = hot.reindex(frame.index, fill_value=False)
        contiguous = pd.Series(frame.index // STEP, index=frame.index).diff().eq(1)
        opened = flags & ~(flags.shift(fill_value=False) & contiguous)
        raw = frame["class"]
        false_alarms += int((opened & raw.eq(0)).sum())
        normal_seconds += int(raw.eq(0).sum()) * STEP
        event = int(row["event"])
        if not event:
            continue
        positive = labels(raw).eq(event)
        onsets = frame.index[positive]
        if not len(onsets):
            continue
        valid = frame.index[opened & positive]
        established = frame.index[raw.eq(event)]
        delay = int(valid[0] - onsets[0]) if len(valid) else None
        lead = (int(established[0] - valid[0]) if len(valid) and len(established)
                and (raw == event + 100).any() else None)
        timing.append(dict(path=row["path"], event=event, first_alert_delay_s=delay,
                           lead_to_established_s=lead))
    report = classification_report(actual, predicted, labels=list(EVENTS), output_dict=True,
                                   zero_division=0)
    return dict(scored_labeled_windows=len(actual), threshold=bundle["threshold"],
                anomaly_average_precision=float(average_precision_score(np.array(actual) != 0, anomaly_scores)),
                macro_f1=report["macro avg"]["f1-score"], per_class={k: report[str(k)] for k in EVENTS},
                false_alerts=false_alarms, normal_well_hours=normal_seconds / 3600,
                false_alerts_per_normal_well_hour=false_alarms / (normal_seconds / 3600),
                missed_events=sum(r["first_alert_delay_s"] is None for r in timing),
                event_records=len(timing), event_timing=timing)


def run(track=False):
    records = manifest()
    def split(name):
        return [r for r in records if r["split"] == name]
    bundle = fit(split("train"), split("validation"))
    metrics = evaluate(bundle, split("test"))
    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as work:
        model = Path(work) / "model.joblib"
        joblib.dump(bundle, model, compress=3)
        metrics["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        path = Path(work) / "metrics.json"
        path.write_text(json.dumps(metrics, indent=2) + "\n")
        if track:
            import mlflow
            mlflow.set_experiment("Petrobras 3W baseline")
            with mlflow.start_run():
                mlflow.log_params(dict(source=PIN, detector="IsolationForest", classifier="RandomForest",
                                       sample_seconds=STEP, threshold=bundle["threshold"]))
                mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (float, int))})
                mlflow.log_artifacts(work)
        for result in (model, path):
            os.replace(result, ARTIFACTS / result.name)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true", help="Log this run to the configured tracking server")
    run(parser.parse_args().mlflow)
