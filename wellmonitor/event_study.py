"""Evaluate event-focused thresholds on unused recordings from held-out wells."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np

from .data import ARTIFACTS, EVENTS, PIN, ROOT, STEP, manifest, read_record
from .evaluation import summarize, tune
from .event_selection import choose_threshold, objective, rank
from .model import predict
from .train import collect, fit, log_comparison

CANDIDATES = ("catboost", "random_forest", "xgboost")
DESTINATION = ARTIFACTS / "events"


def nonoverlapping(previous, additions):
    """Drop a complete new file if any sampled bin was already evaluated at that well."""
    seen = defaultdict(set)
    fresh, excluded = [], []
    for rows, new in ((previous, False), (additions, True)):
        for row in rows:
            bins = read_record(row).index.to_numpy() // STEP
            prior = seen[row["well"]]
            if new and not prior.isdisjoint(bins):
                excluded.append(row["path"])
                continue
            prior.update(bins)
            if new:
                fresh.append(row)
    if not fresh:
        raise ValueError("No unused test recordings after overlap checks")
    return fresh, excluded


def ordinary_threshold(y, scores, classes):
    known = np.isin(y, list(EVENTS))
    return tune(y[known].astype(int), scores[known], classes[known])


def reference(rows):
    """Reproduce the original CatBoost baseline using only the original development set."""
    x, y, _, _ = collect([r for r in rows if r["split"] == "train"], training=True)
    bundle = fit("catboost", x, y.astype(int))
    vx, vy, _, _ = collect([r for r in rows if r["split"] == "validation"])
    bundle["threshold"] = ordinary_threshold(vy, *predict(bundle, vx))
    return bundle


def develop(original, expanded):
    profiles, models, results, traces = {}, {}, {}, {}
    models["baseline"] = reference(original)
    tx, ty, _, profiles["train"] = collect(
        [r for r in expanded if r["split"] == "train"], training=True)
    if set(ty) != set(EVENTS):
        raise ValueError("Expanded training must cover every class")
    vx, vy, records, profiles["validation"] = collect(
        [r for r in expanded if r["split"] == "validation"])
    control = models["baseline"]
    base = summarize(records, *predict(control, vx), control["threshold"])
    results["baseline"] = dict(validation=base)
    limit = base["false_alerts_per_normal_well_hour"]
    print("Validation false alarms per normal hour limit", limit, flush=True)

    for name in CANDIDATES:
        print("Fitting expanded", name, flush=True)
        bundle = fit(name, tx, ty.astype(int))
        if name == "random_forest":
            # Fixed tree accumulation order keeps exact threshold ties stable in API batches.
            bundle["classifier"].n_jobs = 1
        scores, classes = predict(bundle, vx)
        if name == "catboost":
            # Same estimator, calibrated solely on window classification for comparison.
            t = ordinary_threshold(vy, scores, classes)
            models["window_only"] = dict(bundle, threshold=t)
            results["window_only"] = dict(validation=summarize(records, scores, classes, t))
        val, traces[name] = choose_threshold(records, vy, scores, classes, limit)
        bundle["threshold"] = val["threshold"]
        models[name], results[name] = bundle, dict(validation=val)
    winner = max(CANDIDATES, key=lambda n: rank(results[n]["validation"]))
    return winner, models, results, traces, profiles


def short(metrics):
    return {k: v for k, v in metrics.items()
            if k not in ("event_timing", "per_class", "confusion_matrix")}


def stage_metrics(metrics):
    """Separate binary detection from typing on correctly detected abnormal windows."""
    cm = np.asarray(metrics["confusion_matrix"])
    detected = int(cm[1:, 1:].sum())
    positives = int(cm[1:].sum())
    flagged = int(cm[:, 1:].sum())
    correct = int(np.trace(cm[1:, 1:]))
    return dict(anomaly_recall=detected / positives if positives else None,
                anomaly_precision=detected / flagged if flagged else None,
                type_accuracy_on_detected=correct / detected if detected else None,
                detected_abnormal_windows=detected, correctly_typed_windows=correct)


def run(track=False, *, developer=develop, destination=DESTINATION, two_stage=False):
    original, expanded = manifest(), manifest(expanded=True)
    winner, models, results, traces, profiles = developer(original, expanded)
    print("Locked event study selection", winner, flush=True)

    previous = [r for r in original if r["split"] == "test"]
    additions = [r for r in expanded[len(original):] if r["split"] == "test"]
    fresh, excluded = nonoverlapping(previous, additions)
    selection = {name: objective(row["validation"]) for name, row in results.items()}
    print("EVENT_SELECTION", json.dumps(selection))
    cohorts = {"fresh": fresh, "test": previous}
    extra = {}
    files = ["manifest.csv", "event_additions.csv"]
    if two_stage:
        new = manifest(two_stage=True)[len(expanded):]
        # Even files excluded by the previous study cannot be reused as new evidence.
        flow, overlap = nonoverlapping(previous + additions, new)
        cohorts["flow"] = flow
        files.append("flow_holdout.csv")
        extra = dict(flow_paths=[row["path"] for row in flow], flow_excluded=overlap,
                     detector_view=models[winner]["gate"]["view"], event_view=models[winner]["view"])
        print("FLOW_OVERLAP", json.dumps(overlap))
    for split, rows in cohorts.items():
        x, _, timeline, profiles[split] = collect(rows, local=two_stage)
        for name, bundle in models.items():
            results[name][split] = summarize(timeline, *predict(bundle, x), bundle["threshold"])
        del x, timeline
    for name, comparisons in results.items():
        for split, metrics in comparisons.items():
            if two_stage:
                metrics.update(stage_metrics(metrics))
            print("EVENT_RESULT", name, split, json.dumps(short(metrics)))
    print("EVENT_PROFILES", json.dumps(profiles))
    print("EVENT_OVERLAP", json.dumps(excluded))
    for name in ("baseline", winner):
        print("FRESH_TIMING", name, json.dumps(results[name]["fresh"]["event_timing"]))
        if two_stage:
            print("FLOW_TIMING", name, json.dumps(results[name]["flow"]["event_timing"]))

    report = dict(dataset=PIN, selected=winner, splits=profiles, models=results,
                  selection=selection, validation_search=traces, excluded_overlap=excluded,
                  fresh_paths=[r["path"] for r in fresh],
                  manifests={filename: hashlib.sha256((ROOT / "data" / filename).read_bytes()).hexdigest()
                             for filename in files}, **extra)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        work = Path(temp)
        joblib.dump(models[winner], work / "model.joblib", compress=3)
        with (work / "model.joblib").open("rb") as file:
            report["model_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        (work / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (work / "results.md").write_text(render(report))
        if track:
            log_comparison(report, work)
        for filename in ("metrics.json", "results.md", "model.joblib"):
            os.replace(work / filename, destination / filename)


def render(report):
    selected = report["selected"]
    lines = ["# Early warning evaluation", "",
             f"Validation selected **{selected}**. The standard demo stays separate.",
             "The new files come from previously held-out wells. They do not add new wells."]
    groups = [("fresh", "Additional test recordings"), ("test", "Original test recordings"),
              ("validation", "Expanded validation")]
    if "flow_paths" in report:
        groups.insert(0, ("flow", "New flow instability and normal recordings"))
        lines.extend(["", f"The detector uses {report['detector_view']} features and the classifier "
                      f"uses {report['event_view']} features.",
                      f"The overlap check excluded {len(report['flow_excluded'])} flow study files."])
    for split, title in groups:
        p = report["splits"][split]
        e = report["models"][selected][split]
        lines.extend(["", "## " + title, "",
                      f"{p['recordings']} recordings from {p['wells']} wells. "
                      f"Supported labels are {e['supported_labels']}.", "",
                      "| Model | Detected | Correct type | Early | Macro-F1 | Normal in alarm | False alarms/h |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name, comparisons in report["models"].items():
            r = comparisons[split]
            n, k = r["event_records"], r["eligible_transitions"]
            early = f"{r['early_openings']}/{k}" if k else "N/A"
            lines.append(f"| {name} | {n-r['missed_events']}/{n} | {r['correctly_typed_events']}/{n} "
                         f"| {early} | {r['macro_f1']:.3f} | {r['normal_alarm_fraction']:.2%} "
                         f"| {r['false_alerts_per_normal_well_hour']:.3f} |")
    lines.extend(["", "Early means a new alarm during the labeled transition. "
                  "Only recordings with both phases count toward this measure.",
                  f"Excluded {len(report['excluded_overlap'])} additional test files with overlapping time bins."])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true", help="Log the event study separately")
    run(parser.parse_args().mlflow)
