"""Regression tests for simulated outages and robust selection."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from wellmonitor.data import SENSORS
from wellmonitor.features import FEATURES, window_features
from wellmonitor.model import explain, predict
from wellmonitor.robustness import OUTAGE_SENSOR, augment, select, tree_columns
from wellmonitor.train import collect


def sensor_frame():
    values = np.random.default_rng(1).normal(size=(100, len(SENSORS)))
    return pd.DataFrame(values, index=np.arange(0, 1000, 10), columns=SENSORS)


def test_augmentation_preserves_source_and_masks_entire_sensor_groups():
    x = window_features(sensor_frame())
    original = x.copy()
    y = np.arange(len(x))
    masked, labels = augment(x, y)
    pd.testing.assert_frame_equal(x, original)
    pd.testing.assert_frame_equal(masked, augment(x, y)[0])
    np.testing.assert_array_equal(masked.index, x.index[labels])
    assert len(masked) and (masked["P-TPT:coverage"] == 0).all()
    observed = masked[[f"{s}:coverage" for s in SENSORS]].gt(0)
    assert observed.any(axis=1).all()
    for sensor in SENSORS:
        missing = masked[f"{sensor}:coverage"].eq(0)
        stats = [col for col in FEATURES if col.startswith(sensor + ":")
                 and not col.endswith(":coverage")]
        assert masked.loc[missing, stats].isna().all().all()
        pd.testing.assert_frame_equal(masked.loc[~missing, stats],
                                      x.loc[masked.index[~missing], stats])


def test_augmentation_cannot_create_empty_examples():
    frame = sensor_frame()
    frame.loc[:, [s for s in SENSORS if s != OUTAGE_SENSOR]] = np.nan
    x = window_features(frame)
    masked, labels = augment(x, np.ones(len(x)))
    assert masked.empty and not len(labels)


def test_raw_outage_recomputes_availability_and_retains_labels(monkeypatch):
    frame = sensor_frame()
    frame["class"] = 2
    frame.loc[frame.index[-1], [s for s in SENSORS if s != OUTAGE_SENSOR]] = np.nan
    monkeypatch.setattr("wellmonitor.train.read_record", lambda row: frame)
    row = {"well": "a"}
    x, _, _, _ = collect([row])
    off, y, records, profile = collect([row], outage=True)
    assert len(off) == len(x) - 1
    assert profile["missing_fraction"][OUTAGE_SENSOR] == 1
    assert (off["P-TPT:coverage"] == 0).all() and not off["P-TPT:lag_0_observed"].any()
    assert (y == 2).all() and len(records[0][1]) == len(frame)
    assert frame[OUTAGE_SENSOR].notna().all()
    cols = tree_columns("catboost_no_ptpt")
    assert not any(c.startswith("P-TPT:") for c in cols)
    pd.testing.assert_frame_equal(off[cols], x[cols].iloc[:-1])
    assert all(not c.endswith((":mean", ":coverage")) for c in tree_columns("catboost_dynamics"))


def trial(normal, outage, burden=0.05):
    def metrics(f1, alarm):
        return dict(macro_f1=f1, threshold=0.55, normal_alarm_fraction=alarm,
                    supported_labels=[0, 2])
    return dict(validation=metrics(normal, 0.05), validation_outage=metrics(outage, burden))


def test_select_checks_both_scenarios_and_ignores_test_scores():
    results = {"brittle": trial(.9, .3), "balanced": trial(.6, .55),
               "too_noisy": trial(.95, .95, .101)}
    results["brittle"]["test"] = {"macro_f1": 1.0}
    assert select(results) == "balanced"
    with pytest.raises(ValueError, match="No model"):
        select({"noisy": results["too_noisy"]})
    bad = trial(.5, .5)
    bad["validation_outage"]["threshold"] = .7
    with pytest.raises(ValueError, match="one threshold"):
        select({"bad": bad})


def test_explanation_separates_unavailable_sensors_from_unused_features():
    frame = sensor_frame()
    frame["QGL"] = np.nan
    x = window_features(frame)
    columns = tree_columns("catboost_no_ptpt")
    imputer = SimpleImputer(keep_empty_features=True).fit(x[columns])
    data = imputer.transform(x[columns])
    clf = RandomForestClassifier(n_estimators=4, random_state=42).fit(
        data, np.resize([0, 2], len(x)))
    bundle = dict(imputer=imputer, reference=np.median(data, axis=0), classifier=clf,
                  reference_means={s: None for s in SENSORS})
    off = window_features(frame.assign(**{OUTAGE_SENSOR: np.nan}))
    for a, b in zip(predict(bundle, x), predict(bundle, off)):
        np.testing.assert_array_equal(a, b)
    result = explain(bundle, off.tail(1), 2, frame.tail(6))
    assert result["excluded_sensors"] == ["P-TPT"]
    assert result["missing_sensors"] == ["QGL"]
    assert "QGL" in result["reason"] and "P-TPT" in result["reason"]
    contributions = {row["sensor"]: row["contribution"] for row in result["contributions"]}
    assert contributions["P-TPT"] == pytest.approx(0)
    assert sum(contributions.values()) == pytest.approx(
        result["class_probability"] - result["reference_probability"])
