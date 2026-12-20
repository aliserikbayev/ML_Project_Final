"""Verify the locked model, scores, openings and explanations on every fresh recording."""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
from fastapi.testclient import TestClient

from wellmonitor.api import create_app
from wellmonitor.data import STEP, manifest, read_record
from wellmonitor.event_study import DESTINATION
from wellmonitor.features import window_features
from wellmonitor.model import predict
from wellmonitor.replay import payloads


def check(directory, split):
    report = json.loads((directory / "metrics.json").read_text())
    model = directory / "model.joblib"
    bundle = joblib.load(model)
    two_stage = "flow_paths" in report
    rows = {row["path"]: row for row in manifest(expanded=True, two_stage=two_stage)}
    paths = ([r["path"] for r in manifest() if r["split"] == "test"]
             if split == "test" else report[split + "_paths"])
    if two_stage:
        assert set(bundle["gate"]["classifier"].classes_) == {0, 1}
        assert set(bundle["classifier"].classes_) == set(range(1, 10))
    checked = openings = 0
    with tempfile.TemporaryDirectory() as temp:
        app = create_app(model, f"sqlite:///{Path(temp) / 'fresh.db'}")
        with TestClient(app) as client:
            assert client.get("/health").json()["model"] == report["model_sha256"]
            for i, path in enumerate(paths):
                row = rows[path]
                assert row["split"] == "test"
                frame = read_record(row)
                x = window_features(frame, local=two_stage).astype("float32")
                predictions, alerts = [], []
                for start, payload in payloads(row["well"], frame, 500):
                    result = client.post(f"/streams/fresh-{i}/batches/{start}", json=payload)
                    result.raise_for_status()
                    batch = result.json()
                    predictions.extend(batch["predictions"])
                    alerts.extend(batch["alerts"])
                assert [p["ts"] for p in predictions] == x.index.tolist()
                if x.empty:
                    assert not alerts
                    continue
                scores, classes = predict(bundle, x)
                hot = scores >= bundle["threshold"]
                expected = np.where(hot, classes, 0)
                np.testing.assert_array_equal([p["event"] for p in predictions], expected)
                np.testing.assert_allclose([p["score"] for p in predictions], scores, atol=1e-6)
                contiguous = np.diff(x.index.to_numpy() // STEP) == 1
                opened = hot & ~np.r_[False, hot[:-1] & contiguous]
                assert [a["ts"] for a in alerts] == x.index[opened].tolist()
                assert [a["event"] for a in alerts] == expected[opened].tolist()
                assert all(a["reason"] and a["attribution"]["contributions"] for a in alerts)
                if two_stage:
                    for alert in alerts:
                        detail = alert["attribution"]
                        assert detail["conditional_on_anomaly"]
                        assert abs(detail["detection"]["class_probability"] - alert["score"]) < 1e-6
                        for attribution in (detail, detail["detection"]):
                            delta = sum(s["contribution"] for s in attribution["contributions"])
                            total = attribution["reference_probability"] + delta
                            assert abs(total - attribution["class_probability"]) < 1e-6
                    if alerts and not openings:
                        print("EXAMPLE", split, path, alerts[0]["reason"])
                checked += len(scores)
                openings += len(alerts)
    assert checked >= report["models"][report["selected"]][split]["scored_labeled_windows"] > 0
    print(f"Verified {checked} {split} scores and decisions, {openings} explained openings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-stage", action="store_true")
    if parser.parse_args().two_stage:
        from wellmonitor.two_stage import DESTINATION as two_stage_dir
        for name in ("flow", "fresh", "test"):
            check(two_stage_dir, name)
    else:
        check(DESTINATION, "fresh")
