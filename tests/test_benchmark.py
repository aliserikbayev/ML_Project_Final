"""Regression checks for well isolation, alert timing and live model inputs."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from wellmonitor.data import SENSORS, clean_sensors
from wellmonitor.evaluation import event_metrics, labels, tune
from wellmonitor.features import FEATURES, HISTORY, window_features
from wellmonitor.model import predict
from wellmonitor.service import analyze


def test_extreme_placeholders_are_missing_before_float32_conversion():
    frame = pd.DataFrame({"P-PDG": [2.5e7, -3.4e38, 3.4e38, np.inf, np.nan]})
    result = clean_sensors(frame)
    assert result.iloc[0, 0] == 2.5e7
    assert result.iloc[1:].isna().all().all()


def test_all_transients_are_training_targets_but_missing_labels_stay_unknown():
    raw = pd.Series([0, 101, 102, 105, 106, 107, 108, 109, np.nan])
    np.testing.assert_equal(labels(raw).to_numpy(), [0, 1, 2, 5, 6, 7, 8, 9, np.nan])


def test_threshold_handles_ties_and_never_uses_unlabeled_rows():
    y = np.array([0] * 10 + [2, 4])
    scores = np.array([0.2] * 9 + [0.6, 0.8, 0.9])
    threshold = tune(y, scores, np.array([2] * 11 + [4]))
    assert (scores[:10] >= threshold).mean() <= 0.10
    assert (scores[10:] >= threshold).all()


def test_alarm_spanning_transition_gets_no_false_early_credit():
    row = {"event": "2", "path": "example"}
    raw = pd.Series([0, 0, 102, 102, 2], index=range(0, 50, 10))
    decision = pd.Series([0, 2, 2, 2, 2], index=raw.index)
    false, timing = event_metrics(row, raw, decision.ne(0), decision)
    assert false == 1
    assert timing["first_alert_delay_s"] is None
    assert timing["lead_to_established_s"] is None
    decision.iloc[1:3] = 0
    decision.iloc[3] = 4
    _, timing = event_metrics(row, raw, decision.ne(0), decision)
    assert timing["first_alert_delay_s"] == 10
    assert timing["lead_to_established_s"] == 10
    assert not timing["correctly_typed_opening"]


def test_multiclass_stream_matches_offline_across_long_history_and_gaps():
    times = np.r_[np.arange(0, 880, 10), np.arange(950, 1800, 10)]
    values = np.random.default_rng(42).normal(size=(len(times), len(SENSORS)))
    frame = pd.DataFrame(values, index=times, columns=SENSORS)
    frame["QGL"] = np.nan
    x = window_features(frame).astype("float32")
    pd.testing.assert_frame_equal(x.loc[1000:], window_features(frame.loc[950:]).astype("float32"))
    imp = SimpleImputer(keep_empty_features=True).fit(x[FEATURES])
    data = imp.transform(x[FEATURES])
    classifier = RandomForestClassifier(n_estimators=8, random_state=42).fit(
        data, np.resize([0, 2, 4], len(x)))
    bundle = dict(imputer=imp, classifier=classifier, reference=np.median(data, axis=0),
                  detector=None, threshold=0.4)
    scores, event = predict(bundle, x)
    rows = [dict(ts=int(t), sensors=row.dropna().to_dict()) for t, row in frame.iterrows()]
    results, history, active = [], [], False
    for i in range(0, len(rows), 17):
        out, _, history, active = analyze(bundle, history, rows[i:i+17], active)
        results.extend(r for r in out if r["score"] is not None)
        assert len(history) <= HISTORY
    assert [r["ts"] for r in results] == x.index.tolist()
    np.testing.assert_allclose([r["score"] for r in results], scores)
    np.testing.assert_equal([r["event"] for r in results], np.where(scores >= 0.4, event, 0))
