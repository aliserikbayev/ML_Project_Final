"""Inference and exact reference-based Shapley values grouped by sensor."""
import math

import numpy as np

from .data import EVENTS, SENSORS
from .features import STATS

UNITS = ("Pa", "Pa", "Pa", "°C", "m³/s", "%")


def predict(bundle, features):
    data = bundle["imputer"].transform(features)
    scores = -bundle["detector"].score_samples(data)
    classes = bundle["classifier"].predict(data)
    return scores, classes


def explain(bundle, feature, class_id, recent):
    """Compare all sensor coalitions against a fixed normal-training reference."""
    forest = bundle["classifier"]
    actual = bundle["imputer"].transform(feature)[0]
    ref = bundle["reference"]
    n = len(SENSORS)
    ids = np.arange(1 << n)
    present = (ids[:, None] & (1 << np.arange(n))) != 0
    hybrids = np.where(present.repeat(len(STATS), axis=1), actual, ref)
    idx = list(forest.classes_).index(class_id)
    prob = forest.predict_proba(hybrids)[:, idx]
    counts = present.sum(axis=1)
    contributions = []
    for j, sensor in enumerate(SENSORS):
        without = ids[~present[:, j]]
        weights = np.array([1 / (n * math.comb(n - 1, int(k))) for k in counts[without]])
        effect = float(weights @ (prob[without | (1 << j)] - prob[without]))
        pos = j * len(STATS)
        # Only show a measured value when this window contains observations.
        value = float(actual[pos]) if actual[pos + 3] > 0 else None
        samples = recent[sensor].dropna()
        change = float(samples.iloc[-1] - samples.iloc[0]) if len(samples) >= 2 else None
        contributions.append(dict(sensor=sensor, contribution=effect, window_mean=value,
                                  change_within_window=change,
                                  reference_mean=float(ref[pos]), coverage=float(actual[pos + 3]),
                                  unit=UNITS[j]))
    contributions.sort(key=lambda r: -r["contribution"])
    clauses = []
    for r in [r for r in contributions if r["contribution"] > 1e-9][:2]:
        reading = (f"window mean {r['window_mean']:.4g} {r['unit']}, normal reference "
                   f"{r['reference_mean']:.4g} {r['unit']}" if r["window_mean"] is not None
                   else "no reading in this window")
        if r["change_within_window"] is not None:
            reading += f", change over window {r['change_within_window']:+.4g} {r['unit']}"
        clauses.append(f"{r['sensor']} ({reading}, +{100*r['contribution']:.1f} percentage points)")
    reason = (f"Among the modeled events, the classifier favors {EVENTS[class_id]}. "
              + ("Largest positive contributions: " + "; ".join(clauses) + "."
                 if clauses else "No sensor group raised its score above the reference."))
    return dict(reason=reason, reference_probability=float(prob[0]),
                class_probability=float(prob[-1]), contributions=contributions)
