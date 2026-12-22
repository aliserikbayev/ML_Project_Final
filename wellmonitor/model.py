"""Inference and exact reference-based Shapley values grouped by sensor."""
import math

import numpy as np

from .data import EVENTS, SENSORS

UNITS = ("Pa", "Pa", "Pa", "°C", "m³/s", "%")


def transform(bundle, features):
    imputer = bundle["imputer"]
    return imputer.transform(features.loc[:, imputer.feature_names_in_])


def predict(bundle, features):
    classifier = bundle["classifier"]
    if "gate" in bundle:
        gate = bundle["gate"]
        binary = gate["classifier"]
        positive = list(binary.classes_).index(1)
        scores = binary.predict_proba(transform(gate, features))[:, positive]
        # Calibration needs candidate types at every possible threshold.
        # After selection only abnormal windows reach the type classifier.
        hot = scores >= bundle.get("threshold", -np.inf)
        suggested = np.zeros(len(scores), dtype=int)
        if hot.any():
            probs = classifier.predict_proba(transform(bundle, features.loc[hot]))
            suggested[hot] = np.asarray(classifier.classes_)[probs.argmax(axis=1)]
        return scores, suggested
    data = transform(bundle, features)
    if bundle.get("detector") is not None:
        return -bundle["detector"].score_samples(data), classifier.predict(data)
    probabilities = classifier.predict_proba(data)
    classes = np.asarray(classifier.classes_)
    event_columns = classes != 0
    scores = 1.0 - probabilities[:, classes == 0].ravel().astype(float)
    suggested = classes[event_columns][np.argmax(probabilities[:, event_columns], axis=1)]
    return scores, suggested


def explain_component(bundle, feature, class_id, recent, stage="joint"):
    """Compare all 64 sensor coalitions with a component's fixed training reference."""
    classifier = bundle["classifier"]
    actual = transform(bundle, feature)[0]
    ref = bundle["reference"]
    n = len(SENSORS)
    ids = np.arange(1 << n)
    present = (ids[:, None] & (1 << np.arange(n))) != 0
    columns = bundle["imputer"].feature_names_in_
    groups = [SENSORS.index(col.split(":")[0]) for col in columns]
    hybrids = np.where(present[:, groups], actual, ref)
    idx = list(classifier.classes_).index(class_id)
    prob = classifier.predict_proba(hybrids)[:, idx]
    counts = present.sum(axis=1)
    used = {SENSORS[j] for j in groups}
    absent = [s for s in SENSORS if s in used and not recent[s].notna().any()]
    excluded = [s for s in SENSORS if s not in used]
    contributions = []
    for j, sensor in enumerate(SENSORS):
        without = ids[~present[:, j]]
        weights = np.array([1 / (n * math.comb(n - 1, int(k))) for k in counts[without]])
        effect = float(weights @ (prob[without | (1 << j)] - prob[without]))
        samples = recent[sensor].dropna()
        value = float(samples.mean()) if len(samples) else None
        if "reference_means" in bundle:
            reference_mean = bundle["reference_means"][sensor]
        else:
            reference_mean = float(ref[list(columns).index(f"{sensor}:mean")])
        change = float(samples.iloc[-1] - samples.iloc[0]) if len(samples) >= 2 else None
        prior = feature.iloc[0].get(f"{sensor}:prior_mean", np.nan)
        local = f"{sensor}:mean_z" in columns
        prior = float(prior) if local and np.isfinite(prior) else None
        contributions.append(dict(sensor=sensor, contribution=effect, window_mean=value,
                                  prior_mean=prior,
                                  change_within_window=change,
                                  reference_mean=reference_mean, coverage=len(samples) / len(recent),
                                  unit=UNITS[j]))
    contributions.sort(key=lambda r: -r["contribution"])
    clauses = []
    limit = 2 if stage == "joint" else 1
    for r in [r for r in contributions if r["contribution"] > 1e-9][:limit]:
        reading = "no reading in this window"
        if r["window_mean"] is not None:
            reading = f"window mean {r['window_mean']:.4g} {r['unit']}"
            if r["prior_mean"] is not None:
                reading += f", earlier well mean {r['prior_mean']:.4g} {r['unit']}"
            elif r["reference_mean"] is not None:
                label = "event training median" if stage == "type" else "normal training median"
                reading += f", {label} {r['reference_mean']:.4g} {r['unit']}"
        if r["change_within_window"] is not None:
            reading += f", change over window {r['change_within_window']:+.4g} {r['unit']}"
        clauses.append(f"{r['sensor']} ({reading}, +{100*r['contribution']:.1f} percentage points)")
    evidence = " and ".join(clauses)
    fallback = "No sensor group raised the score above its reference."
    if stage == "detection":
        reason = (f"The largest increase over the normal reference came from {evidence}."
                  if evidence else fallback)
    elif stage == "type":
        reason = (f"Given an anomaly, the top event is {EVENTS[class_id]} (score {prob[-1]:.1%}). "
                  + (f"The largest increase over the event reference came from {evidence}."
                     if evidence else fallback))
    else:
        reason = (f"Among the modeled events, the classifier favors {EVENTS[class_id]}. "
                  + (f"The strongest contributions came from {evidence}." if evidence else fallback))
    if absent and stage != "detection":
        reason += (f" No readings in the last {len(recent)} samples for {', '.join(absent)}."
                   " Missing data can affect this estimate.")
    if excluded:
        reason += f" The classifier excludes features from {', '.join(excluded)}."
    return dict(reason=reason, missing_sensors=absent, excluded_sensors=excluded,
                reference_probability=float(prob[0]),
                class_probability=float(prob[-1]), contributions=contributions)


def explain(bundle, feature, class_id, recent):
    """Keep the type attribution and explain the gate independently on two-stage alerts."""
    if "gate" not in bundle:
        return explain_component(bundle, feature, class_id, recent)
    detection = explain_component(bundle["gate"], feature, 1, recent, "detection")
    event = explain_component(bundle, feature, class_id, recent, "type")
    event["detection"] = detection
    event["conditional_on_anomaly"] = True
    event["reason"] = detection["reason"] + " " + event["reason"]
    return event
