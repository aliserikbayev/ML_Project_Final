"""Causal well normalization, routing and attribution checks."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from wellmonitor.data import SENSORS, manifest
from wellmonitor.event_study import stage_metrics
from wellmonitor.features import HISTORY, LOCAL, window_features
from wellmonitor.model import explain, predict
from wellmonitor.service import analyze


def sample(n=145):
    data = np.random.default_rng(5).normal(10, 3, (n, len(SENSORS)))
    return pd.DataFrame(data, columns=SENSORS, index=np.arange(n) * 10)


def test_new_recordings_only_come_from_existing_test_wells():
    old = manifest(expanded=True)
    rows = manifest(two_stage=True)
    new = rows[len(old):]
    assert len(new) == 195
    assert rows[:len(old)] == old
    assert all(r["split"] == "test" for r in new)
    assert {r["well"] for r in new} <= {r["well"] for r in old if r["split"] == "test"}
    assert {int(r["event"]) for r in new} == {0, 4}
    assert len(set(r["git_blob"] for r in rows)) == len(rows)


def test_local_reference_excludes_window_future_and_previous_block():
    frame = sample()
    result = window_features(frame, local=True)
    prior = frame["P-PDG"].iloc[11:65]
    current = frame["P-PDG"].iloc[65:71]
    assert result.loc[700, "P-PDG:prior_mean"] == pytest.approx(prior.mean())
    assert result.loc[700, "P-PDG:mean_z"] == pytest.approx(
        (current.mean() - prior.mean()) / prior.std(ddof=0))
    assert np.isnan(result.loc[100, "P-PDG:mean_z"])
    pd.testing.assert_series_equal(result.loc[700], window_features(frame.loc[:700], local=True).iloc[-1])
    changed = frame.copy()
    changed.loc[650:, "P-PDG"] *= 5
    assert window_features(changed, local=True).loc[700, "P-PDG:prior_mean"] == pytest.approx(prior.mean())
    gap = window_features(frame.drop(640), local=True)
    assert np.isnan(gap.loc[700, "P-PDG:mean_z"])
    pd.testing.assert_frame_equal(gap.loc[700:], window_features(frame.loc[650:], local=True))


def test_constant_missing_and_outlier_readings_remain_finite_or_missing():
    frame = sample()
    frame["QGL"] = np.nan
    frame["P-TPT"] = 0
    frame.loc[600, "P-TPT"] = 1000
    x = window_features(frame, local=True)
    assert x["QGL:mean_z"].isna().all()
    assert x.loc[600, "P-TPT:last_z"] == 20
    assert not np.isinf(x[LOCAL].to_numpy()).any()


def make_bundle(x):
    def part(labels):
        imputer = SimpleImputer(keep_empty_features=True)
        data = imputer.fit_transform(x[LOCAL])
        clf = RandomForestClassifier(n_estimators=7, random_state=5).fit(
            data, np.resize(labels, len(x)))
        return dict(imputer=imputer, classifier=clf, reference=np.median(data, axis=0),
                    reference_means={s: None for s in SENSORS})
    return dict(part([2, 4, 5]), gate=part([0, 1]), threshold=.5, local=True)


def test_type_classifier_only_sees_positive_windows(monkeypatch):
    frame = sample()
    x = window_features(frame, local=True).astype("float32")
    bundle = make_bundle(x)
    counts = []
    predict_proba = bundle["classifier"].predict_proba

    def record(values):
        counts.append(len(values))
        return predict_proba(values)

    monkeypatch.setattr(bundle["classifier"], "predict_proba", record)
    scores, types = predict(bundle, x)
    hot = scores >= bundle["threshold"]
    assert 0 < hot.sum() < len(x)
    assert counts == [int(hot.sum())]
    assert (types[~hot] == 0).all() and (types[hot] > 0).all()
    predict(dict(bundle, threshold=1.1), x)
    assert len(counts) == 1
    i = np.flatnonzero(hot)[-1]
    result = explain(bundle, x.iloc[[i]], int(types[i]), frame.loc[:x.index[i]].tail(6))
    assert result["conditional_on_anomaly"]
    assert result["detection"]["class_probability"] == pytest.approx(scores[i])
    for part in (result, result["detection"]):
        assert sum(c["contribution"] for c in part["contributions"]) == pytest.approx(
            part["class_probability"] - part["reference_probability"])


def test_two_stage_stream_matches_across_chunks_and_gaps():
    frame = sample().drop(800)
    x = window_features(frame, local=True).astype("float32")
    bundle = make_bundle(x)
    bundle["threshold"] = 0.0
    rows = [dict(ts=int(t), sensors=row.to_dict()) for t, row in frame.iterrows()]
    outputs, alerts, history, active = [], [], [], False
    for start in range(0, len(rows), 19):
        out, incidents, history, active = analyze(bundle, history, rows[start:start + 19], active)
        outputs.extend(o for o in out if o["score"] is not None)
        alerts.extend(incidents)
        assert len(history) <= HISTORY
    scores, labels = predict(bundle, x)
    np.testing.assert_array_equal([o["event"] for o in outputs], labels)
    np.testing.assert_allclose([o["score"] for o in outputs], scores)
    assert [a["ts"] for a in alerts] == [50, 860]
    assert all(a["attribution"]["conditional_on_anomaly"] for a in alerts)


def test_stage_metrics_separate_misses_false_alarms_and_wrong_types():
    metrics = stage_metrics({"confusion_matrix": [[8, 1, 1], [3, 2, 1], [1, 0, 3]]})
    assert metrics["anomaly_recall"] == pytest.approx(6 / 10)
    assert metrics["anomaly_precision"] == pytest.approx(6 / 8)
    assert metrics["type_accuracy_on_detected"] == pytest.approx(5 / 6)
    empty = stage_metrics({"confusion_matrix": [[8, 0], [1, 0]]})
    assert empty["type_accuracy_on_detected"] is None
