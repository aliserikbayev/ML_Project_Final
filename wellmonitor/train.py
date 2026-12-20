"""Compare models on disjoint wells and export the validation winner for serving."""
import argparse
from collections import Counter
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

from .data import ARTIFACTS, EVENTS, PIN, ROOT, SENSORS, STEP, manifest, read_record
from .evaluation import labels, summarize, tune
from .features import MASKS, SEQUENCE, window_features
from .model import predict
from .robustness import OUTAGE_SENSOR, VARIANTS, augment, select, tree_columns

LIGHT = ("isolation_forest", "random_forest")
FULL = (*LIGHT, "xgboost", "catboost", "lstm")


def collect(rows, training=False, outage=False, local=False):
    frames, targets, records = [], [], []
    missing = Counter()
    samples = 0
    rng = np.random.default_rng(42)
    for row in rows:
        frame = read_record(row)
        if outage:
            frame = frame.assign(**{OUTAGE_SENSOR: np.nan})
        missing.update(frame[list(SENSORS)].isna().sum().to_dict())
        samples += len(frame)
        x = window_features(frame, local=local)
        y = labels(frame["class"].reindex(x.index))
        if training:
            # Bound the influence and memory cost of exceptionally long recordings.
            indices = np.flatnonzero(y.isin(EVENTS))
            if len(indices) > 1800:
                indices = np.sort(rng.choice(indices, 1800, replace=False))
            x, y = x.iloc[indices], y.iloc[indices]
        else:
            records.append((row, frame["class"], x.index))
        frames.append(x.astype("float32"))
        targets.append(y)
    target = pd.concat(targets, ignore_index=True)
    profile = dict(wells=len({r["well"] for r in rows}), recordings=len(rows), sampled_rows=samples,
                   missing_fraction={s: round(missing[s] / samples, 5) for s in SENSORS},
                   labeled_windows={str(k): int((target == k).sum()) for k in EVENTS})
    return pd.concat(frames, ignore_index=True), target.to_numpy(), records, profile


def fit(name, x, y):
    columns = SEQUENCE + MASKS if name == "lstm" else tree_columns(name)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    data = imputer.fit_transform(x[columns])
    normal = y == 0
    reference = np.median(data[normal], axis=0)
    means = {}
    for sensor in SENSORS:
        values = x.loc[normal, f"{sensor}:mean"].dropna()
        means[sensor] = float(values.median()) if len(values) else None
    detector = None
    if name in LIGHT:
        classifier = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_depth=16,
                                            class_weight="balanced_subsample", random_state=42, n_jobs=2)
        if name == "isolation_forest":
            detector = IsolationForest(n_estimators=100, random_state=42).fit(data[normal])
            data, y = data[~normal], y[~normal]
    elif name == "xgboost":
        from xgboost import XGBClassifier
        classifier = XGBClassifier(n_estimators=80, max_depth=5, learning_rate=0.12,
                                   tree_method="hist", n_jobs=2, random_state=42)
    elif name == "catboost" or name in VARIANTS:
        from catboost import CatBoostClassifier
        classifier = CatBoostClassifier(iterations=80, depth=5, learning_rate=0.12, thread_count=2,
                                        random_seed=42, verbose=False, allow_writing_files=False)
    elif name == "lstm":
        from .sequence import SequenceClassifier
        classifier = SequenceClassifier()
    else:
        raise ValueError(f"Unknown model: {name}")
    if name in ("catboost_masked", "catboost_dynamics"):
        masked, extra_labels = augment(x, y)
        if len(masked):
            data = np.concatenate([data, imputer.transform(masked[columns])])
            y = np.concatenate([y, extra_labels])
    if name in ("xgboost", "catboost", *VARIANTS):
        counts = np.bincount(y)
        weights = np.sqrt(len(y) / counts[y])
        classifier.fit(data, y, sample_weight=weights / weights.mean())
    else:
        classifier.fit(data, y)
    return dict(name=name, detector=detector, classifier=classifier, imputer=imputer,
                reference=reference, reference_means=means, source_commit=PIN)


def log_run(name, result, work, selected):
    import mlflow
    with mlflow.start_run(run_name=name):
        mlflow.log_params(dict(source=PIN, model=name, sample_seconds=STEP, selected=selected,
                               threshold=result["validation"]["threshold"], seed=42))
        for split, metrics in result.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in metrics.items()
                                if isinstance(v, (float, int))})
        mlflow.log_dict(result, "evaluation.json")
        if selected:
            for filename in ("model.joblib", "metrics.json"):
                mlflow.log_artifact(str(work / filename))


def log_comparison(report, work):
    import mlflow
    title = "Petrobras 3W event study" if "fresh_paths" in report else "Petrobras 3W comparison"
    if "flow_paths" in report:
        title = "Petrobras 3W two-stage study"
    experiment = mlflow.set_experiment(title)
    for name, result in report["models"].items():
        log_run(name, result, work, name == report["selected"])
    return experiment.experiment_id


def run(track=False, full=False, robust=False):
    rows = manifest()
    groups = {k: [r for r in rows if r["split"] == k] for k in ("train", "validation", "test")}
    train_x, train_y, _, train_profile = collect(groups["train"], training=True)
    train_y = train_y.astype(int)
    if set(train_y) != set(EVENTS):
        raise ValueError(f"Training labels missing: {set(EVENTS) - set(train_y)}")
    vx, vy, validation, val_profile = collect(groups["validation"])
    valid = np.isin(vy, list(EVENTS))
    profiles = {"train": train_profile, "validation": val_profile}
    names = FULL if full or robust else LIGHT
    if robust:
        names += VARIANTS
        ox, _, outage_records, profiles["validation_outage"] = collect(
            groups["validation"], outage=True)
    print("Development profile", train_profile, val_profile, flush=True)
    # An experimental run must never overwrite the model used by the demo.
    destination = ARTIFACTS / "robustness" if robust else ARTIFACTS
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=destination) as directory:
        work = Path(directory)
        for name in names:
            print(f"Fitting {name}", flush=True)
            bundle = fit(name, train_x, train_y)
            scores, classes = predict(bundle, vx)
            threshold = tune(vy[valid].astype(int), scores[valid], classes[valid])
            bundle["threshold"] = threshold
            results[name] = {"validation": summarize(validation, scores, classes, threshold)}
            if robust:
                results[name]["validation_outage"] = summarize(
                    outage_records, *predict(bundle, ox), threshold)
                print("VALIDATED", name, json.dumps({
                    split: {k: metrics[k] for k in ("macro_f1", "normal_alarm_fraction",
                                                   "correctly_typed_events", "missed_events")}
                    for split, metrics in results[name].items()}), flush=True)
            joblib.dump(bundle, work / f"{name}.joblib", compress=3)
            del bundle

        def rank(name):
            metrics = results[name]["validation"]
            return metrics["macro_f1"], -metrics["normal_alarm_fraction"]

        winner = select(results) if robust else max(names, key=rank)
        if robust:
            del ox, outage_records
        print(f"Locked selection from validation: {winner}", flush=True)
        del train_x, train_y, vx
        tx, _, test, profiles["test"] = collect(groups["test"])
        for name in names:
            path = work / f"{name}.joblib"
            bundle = joblib.load(path)
            scores, classes = predict(bundle, tx)
            results[name]["test"] = summarize(test, scores, classes, bundle["threshold"])
            if name == winner:
                path.rename(work / "model.joblib")
            else:
                path.unlink()
        report = dict(selected=winner, dataset=PIN, splits=profiles, models=results)
        with (work / "model.joblib").open("rb") as file:
            report["model_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        report["manifest_sha256"] = hashlib.sha256((ROOT / "data/manifest.csv").read_bytes()).hexdigest()
        (work / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if track:
            log_comparison(report, work)
        for result in (work / "metrics.json", work / "model.joblib"):
            os.replace(result, destination / result.name)
    print("SPLITS", json.dumps(profiles))
    for name, comparison in results.items():
        for split, metrics in comparison.items():
            print("RESULT", name, split, json.dumps({k: v for k, v in metrics.items()
                                                    if k not in ("per_class", "confusion_matrix", "event_timing")}))
    print("CLASS_RESULTS", json.dumps(results[winner]["test"]["per_class"]))
    print("TIMING", json.dumps(results[winner]["test"]["event_timing"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true", help="Track one MLflow run per candidate")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Also fit XGBoost, CatBoost and a CPU LSTM")
    mode.add_argument("--robust", action="store_true",
                      help="Compare eight candidates and write the experiment to artifacts/robustness")
    args = parser.parse_args()
    run(args.mlflow, args.full, args.robust)
