"""Compare the served model with offline scoring for a complete held-out replay."""
import json
from urllib.request import urlopen

import joblib
import numpy as np

from wellmonitor.data import ARTIFACTS, manifest, read_record
from wellmonitor.features import window_features
from wellmonitor.model import predict
from wellmonitor.replay import send_batches


def check():
    bundle = joblib.load(ARTIFACTS / "model.joblib")
    report = json.loads((ARTIFACTS / "metrics.json").read_text())
    with urlopen("http://127.0.0.1:8000/health", timeout=10) as response:
        assert json.load(response)["model"] == report["model_sha256"]
    checked = 0
    for i, row in enumerate(r for r in manifest() if r["split"] == "test"):
        frame = read_record(row)
        x = window_features(frame).astype("float32")
        if x.empty:
            continue
        scores, classes = predict(bundle, x)
        expected = np.where(scores >= bundle["threshold"], classes, 0)
        actual = []
        for batch in send_batches("http://127.0.0.1:8000", f"parity-{i}", row["well"], frame, 500):
            actual.extend(batch["predictions"])
        assert [r["ts"] for r in actual] == x.index.tolist()
        np.testing.assert_allclose([r["score"] for r in actual], scores, atol=1e-6)
        np.testing.assert_array_equal([r["event"] for r in actual], expected)
        checked += len(actual)
    assert checked > 0
    print(f"Verified {checked} offline and API scores and decisions")


if __name__ == "__main__":
    check()
