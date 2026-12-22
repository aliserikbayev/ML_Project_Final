"""Training-only sensor outages and validation-only model selection."""
import numpy as np

from .data import SENSORS
from .evaluation import MAX_NORMAL_ALARM
from .features import FEATURES

OUTAGE_SENSOR = "P-TPT"
VARIANTS = ("catboost_no_ptpt", "catboost_masked", "catboost_dynamics")


def tree_columns(name):
    if name == "catboost_no_ptpt":
        return [c for c in FEATURES if not c.startswith(OUTAGE_SENSOR + ":")]
    if name == "catboost_dynamics":
        return [c for c in FEATURES if not c.endswith((":mean", ":coverage"))]
    return FEATURES


def augment(x, y, seed=42):
    """Add at most one partially observed view of each training window.

    Remove the whole P-TPT group and randomly hide other sensors. Keep at
    least one current reading and one sensor with two observations. Do not
    impute artificial outages until after the training medians are frozen.
    """
    rng = np.random.default_rng(seed)
    hidden = rng.random((len(x), len(SENSORS))) < 0.30
    hidden[:, SENSORS.index(OUTAGE_SENSOR)] = True
    latest = x[[f"{s}:lag_0" for s in SENSORS]].notna().to_numpy()
    repeated = x[[f"{s}:range" for s in SENSORS]].notna().to_numpy()
    usable = ((latest & ~hidden).any(axis=1) & (repeated & ~hidden).any(axis=1)
              & (latest & hidden).any(axis=1))
    masked = x.loc[usable, FEATURES].copy()
    for j, sensor in enumerate(SENSORS):
        group = [c for c in FEATURES if c.startswith(sensor + ":")]
        mask = hidden[usable, j]
        masked.loc[mask, group] = np.nan
        masked.loc[mask, f"{sensor}:coverage"] = 0.0
    return masked, y[usable]


def select(results):
    """Use only ordinary and outage validation metrics at one fixed threshold."""
    eligible = {}
    for name, result in results.items():
        normal = result["validation"]
        outage = result["validation_outage"]
        if normal["threshold"] != outage["threshold"]:
            raise ValueError("Model must use one threshold across both scenarios")
        if normal["supported_labels"] != outage["supported_labels"]:
            raise ValueError("Cannot compare different validation label sets")
        burden = max(normal["normal_alarm_fraction"], outage["normal_alarm_fraction"])
        if burden <= MAX_NORMAL_ALARM:
            floor = min(normal["macro_f1"], outage["macro_f1"])
            eligible[name] = (floor, normal["macro_f1"], -burden)
    if not eligible:
        raise ValueError("No model meets the normal alarm limit in both validation scenarios")
    return max(eligible, key=eligible.get)
