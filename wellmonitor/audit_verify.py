"""Recheck file coverage, labels and streaming parity for the audit winner."""
import hashlib
import json
from collections import Counter, defaultdict

import joblib
import numpy as np

from .data import EVENTS, RAW, ROOT, SENSORS, STEP, git_blob, manifest, read_record
from .evaluation import labels
from .features import window_features
from .model import predict
from .service import analyze
from .well_audit import OUT


def census(rows):
    seen = defaultdict(set)
    counts, abnormal = Counter(), Counter()
    repeats = samples = 0
    for row in rows:
        if git_blob(RAW / row["path"]) != row["git_blob"]:
            raise ValueError(f"Recording mismatch {row['path']}")
        frame = read_record(row)
        well = row["well"]
        bins = set(frame.index // STEP)
        repeats += len(seen[well] & bins)
        samples += len(bins)
        seen[well].update(bins)
        y = labels(frame["class"].reindex(window_features(frame).index))
        known = y.isin(EVENTS)
        counts[well] += int(known.sum())
        abnormal[well] += int((known & (y != 0)).sum())
    return dict(sampled_bins=samples, repeated_bins=repeats, known=counts, abnormal=abnormal,
                empty=sorted(k for k in counts if not counts[k]))


def parity(bundle, row):
    frame = read_record(row)
    x = window_features(frame, local=bundle.get("local", False)).astype("float32")
    scores, types = predict(bundle, x)
    expected = np.where(scores >= bundle["threshold"], types, 0)
    samples = [dict(ts=int(ts), sensors={k: v for k, v in readings.items() if np.isfinite(v)})
               for ts, readings in frame[list(SENSORS)].to_dict("index").items()]
    history, active, outputs, alerts = [], False, [], []
    for start in range(0, len(samples), 200):
        decisions, batch, history, active = analyze(
            bundle, history, samples[start:start+200], active)
        outputs.extend(r for r in decisions if r["score"] is not None)
        alerts.extend(batch)
    np.testing.assert_array_equal([r["ts"] for r in outputs], x.index.to_numpy())
    np.testing.assert_allclose([r["score"] for r in outputs], scores, rtol=1e-6)
    np.testing.assert_array_equal([r["event"] for r in outputs], expected)
    if not alerts or not all(r["reason"] and len(r["attribution"]["contributions"]) == len(SENSORS)
                             for r in alerts):
        raise ValueError("Expected an explanation and six contributions for every alert")
    return dict(path=row["path"], readings=len(samples), predictions=len(outputs), alerts=len(alerts))


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    model = OUT / "model.joblib"
    if hashlib.sha256(model.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("Model and metrics differ")
    if hashlib.sha256((ROOT / "data/manifest.csv").read_bytes()).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Manifest changed since training")
    rows = manifest()
    checks = {s: census([r for r in rows if r["split"] == s]) for s in ("train", "validation", "test")}
    # Select a short alert-producing file after evaluation solely to test the serving path.
    metrics = report["models"][report["selected"]]["test"]
    paths = {e["path"] for e in metrics["event_timing"] if e["correctly_typed_opening"]}
    if not paths:
        paths = {e["path"] for e in metrics["event_timing"] if e["first_alert_delay_s"] is not None}
    if not paths:
        raise ValueError("No detected event available for an alert parity check")
    row = min((r for r in rows if r["path"] in paths), key=lambda r: len(read_record(r)))
    checks["replay"] = parity(joblib.load(model), row)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks["replay"]))


if __name__ == "__main__":
    main()
