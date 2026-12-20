from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer

from wellmonitor.api import create_app
from wellmonitor.data import SENSORS, manifest
from wellmonitor.features import FEATURES, window_features
from wellmonitor.service import analyze


@pytest.fixture
def bundle():
    rng = np.random.default_rng(10)
    raw = rng.normal(size=(70, len(FEATURES)))
    frame = pd.DataFrame(raw, columns=FEATURES)
    imputer = SimpleImputer(keep_empty_features=True).fit(frame)
    return dict(imputer=imputer, detector=IsolationForest(n_estimators=8, random_state=10).fit(raw),
                classifier=RandomForestClassifier(n_estimators=6, random_state=10).fit(
                    raw, np.where(raw[:, 0] > 0, 2, 4)), reference=np.median(raw, axis=0),
                threshold=0.0)


def inputs(times):
    return [dict(ts=t, sensors={SENSORS[0]: float(t), SENSORS[1]: 100 - float(t)}) for t in times]


def test_wells_are_disjoint():
    rows = manifest()
    ids = [{r["well"] for r in rows if r["split"] == s} for s in ("train", "validation", "test")]
    assert [len(x) for x in ids] == [27, 6, 7]
    assert len(set.union(*ids)) == sum(map(len, ids))
    for split in ("train", "test"):
        assert {int(r["event"]) for r in rows if r["split"] == split} == set(range(10))
    assert len({r["path"] for r in rows}) == len(rows)


def test_causal_windows_and_gaps():
    frame = pd.DataFrame(np.nan, index=[0, 1, 10, 20, 30, 40, 50, 60, 80], columns=SENSORS)
    frame[SENSORS[0]] = frame.index * 2
    x = window_features(frame)
    assert list(x.index) == [50, 60]
    assert x.loc[50, "P-PDG:slope_per_second"] == pytest.approx(2)
    assert x.loc[50, "P-PDG:range"] == 100
    assert x.loc[50, "QGL:coverage"] == 0
    pd.testing.assert_series_equal(x.loc[50], window_features(frame.loc[:50]).loc[50])


def test_chunking_warmup_and_explanation(bundle):
    rows = inputs([0, 2, 10, 20, 30, 40, 50, 60, 81, 90, 100, 110, 120, 130])
    expected, incidents, _, _ = analyze(bundle, [], rows, False)
    a, first, history, active = analyze(bundle, [], rows[:7], False)
    b, second, _, _ = analyze(bundle, history, rows[7:], active)
    assert a + b == expected
    assert first + second == incidents
    assert [a["ts"] for a in incidents] == [50, 130]
    for a in incidents:
        info = a["attribution"]
        assert sum(r["contribution"] for r in info["contributions"]) == pytest.approx(
            info["class_probability"] - info["reference_probability"])
        qgl = next(r for r in info["contributions"] if r["sensor"] == "QGL")
        assert qgl["window_mean"] is None


def test_api_retry_restart_and_atomic_rejection(bundle, tmp_path):
    model = tmp_path / "model.joblib"
    joblib.dump(bundle, model)
    url = "sqlite:///" + str(tmp_path / "test.db")
    route = "/streams/field/batches/one"
    body = {"well": "WELL-1", "readings": inputs(range(0, 70, 10))}
    with TestClient(create_app(model, url)) as api:
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda _: api.post(route, json=body), range(2)))
        assert [r.status_code for r in replies] == [200, 200]
        assert replies[0].json() == replies[1].json()
        assert len(api.get("/streams/field/alerts").json()) == 1
        assert api.post(route, json=dict(body, well="another")).status_code == 409
    with TestClient(create_app(model, url)) as api:
        assert api.post(route, json=body).json() == replies[0].json()
        assert api.post(route + "2", json=body).status_code == 409
        bad = {"well": "WELL-1", "readings": inputs([70, 68])}
        assert api.post(route + "3", json=bad).status_code == 422
        valid = {"well": "WELL-1", "readings": inputs([70])}
        assert api.post(route + "3", json=valid).json()["predictions"][0]["status"] == "alert_active"
