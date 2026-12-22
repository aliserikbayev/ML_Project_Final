"""Controlled CatBoost ablation on the 142-file demo cohort. Run separately from serving."""
import hashlib
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve

from .data import ARTIFACTS, EVENTS, PIN, ROOT, manifest
from .evaluation import summarize
from .event_selection import choose_threshold, objective, rank
from .event_study import ordinary_threshold, short, stage_metrics
from .features import FEATURES, LOCAL
from .model import predict
from .train import collect, fit

OUT = ARTIFACTS / "well_audit"
RELATIVE = LOCAL + [c for c in FEATURES if c.endswith((":range", ":slope_per_second"))]


def well_weights(y, wells):
    """Keep square-root class mass but distribute each class equally among its wells."""
    labels, wells = np.asarray(y), np.asarray(wells)
    if not len(labels) or len(labels) != len(wells):
        raise ValueError("Need one well per training window")
    counts = pd.DataFrame({"event": labels, "well": wells})
    group = counts.groupby("event")["well"]
    labels_per_well = counts.groupby(["event", "well"])["well"].transform("size")
    mass = np.sqrt(group.transform("size")) / group.transform("nunique")
    weights = (mass / labels_per_well).to_numpy()
    return weights / weights.mean()


def sampled_training(rows):
    """Use the demo sampler and track well IDs outside all model inputs."""
    rng = np.random.default_rng(42)
    frames, labels, ids = [], [], []
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Training received a non-training well")
        frame, y, _, _ = collect([row], local=True)
        idx = np.flatnonzero(np.isin(y, list(EVENTS)))
        if len(idx) > 1800:
            idx = np.sort(rng.choice(idx, 1800, replace=False))
        frames.append(frame.iloc[idx])
        labels.append(y[idx])
        ids.extend([row["well"]] * len(idx))
    return pd.concat(frames, ignore_index=True), np.concatenate(labels).astype(int), ids


def variant(base, x, y, relative, weights):
    """Clone hyperparameters and refit both preprocessing and model on training rows."""
    from catboost import CatBoostClassifier

    cols = RELATIVE if relative else FEATURES
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    data = imp.fit_transform(x[cols])
    clf = CatBoostClassifier(**base["classifier"].get_params())
    clf.fit(data, y, sample_weight=weights)
    return dict(base, classifier=clf, imputer=imp, local=relative,
                reference=np.median(data[y == 0], axis=0))


def pr_points(y, scores):
    """Max precision at each minimum recall for a compact, monotone plot. AP uses raw scores."""
    known = np.isin(y, list(EVENTS))
    truth = y[known] != 0
    if not truth.any() or truth.all():
        raise ValueError("A precision-recall curve needs normal and abnormal labels")
    precision, recall, _ = precision_recall_curve(truth, np.asarray(scores)[known])
    grid = np.linspace(0, 1, 101)
    best = np.maximum.accumulate(precision)
    idx = np.searchsorted(-recall, -grid, side="right") - 1
    return {"prevalence": float(truth.mean()), "precision": best[idx].round(6).tolist()}


def record(metrics, y, scores):
    return dict(metrics, **stage_metrics(metrics), pr=pr_points(y, scores),
                selection=objective(metrics))


def develop(rows):
    x, y, ids = sampled_training([r for r in rows if r["split"] == "train"])
    if set(y) != set(EVENTS):
        raise ValueError("Training must contain all ten labels")
    vx, vy, timeline, _ = collect([r for r in rows if r["split"] == "validation"], local=True)
    print("Training", len(y), "windows on", len(set(ids)), "wells", flush=True)
    base = fit("catboost", x, y)
    scores, events = predict(base, vx)
    base["threshold"] = ordinary_threshold(vy, scores, events)
    control = summarize(timeline, scores, events, base["threshold"])
    limit = control["false_alerts_per_normal_well_hour"]
    results = {"demo": {"validation": record(control, vy, scores)}}
    models = {"demo": base}
    well = well_weights(y, ids)
    standard = np.sqrt(len(y) / np.bincount(y)[y])
    weights = standard / standard.mean()
    candidates = {"retuned": None, "equal_wells": (False, well),
                  "relative": (True, weights), "relative_equal": (True, well)}
    for name, spec in candidates.items():
        model = dict(base) if spec is None else variant(base, x, y, *spec)
        scores, events = predict(model, vx)
        val, trace = choose_threshold(timeline, vy, scores, events, limit)
        model["threshold"] = val["threshold"]
        models[name] = model
        results[name] = {"validation": record(val, vy, scores), "search": trace}
        print("Validation", name, objective(val), flush=True)
    winner = max(results, key=lambda name: rank(results[name]["validation"]))
    return winner, models, results

def run():
    rows = manifest()
    winner, models, results = develop([r for r in rows if r["split"] != "test"])
    print("Locked on validation:", winner, flush=True)
    tx, ty, timeline, _ = collect([r for r in rows if r["split"] == "test"], local=True)
    for name, model in models.items():
        scores, events = predict(model, tx)
        test = summarize(timeline, scores, events, model["threshold"])
        results[name]["test"] = record(test, ty, scores)
        print("Test", name, short(dict(test, **stage_metrics(test))), flush=True)
    report = dict(selected=winner, dataset=PIN, models=results,
                  manifest_sha256=hashlib.sha256((ROOT / "data/manifest.csv").read_bytes()).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        bundle, metrics = Path(tmp) / "model.joblib", Path(tmp) / "metrics.json"
        joblib.dump(models[winner], bundle, compress=3)
        report["model_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        bundle.replace(OUT / bundle.name)
        metrics.replace(OUT / metrics.name)
    print("Results:", OUT, flush=True)


if __name__ == "__main__":
    run()
