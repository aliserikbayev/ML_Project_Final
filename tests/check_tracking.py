"""Read back every candidate and the selected model from an isolated MLflow store."""
from contextlib import chdir
import argparse
import hashlib
import json
import tempfile

import mlflow
from mlflow.tracking import MlflowClient

from wellmonitor.data import ARTIFACTS
from wellmonitor.train import FULL, log_comparison
from wellmonitor.robustness import VARIANTS


def check(directory, expected_models, splits):
    report = json.loads((directory / "metrics.json").read_text())
    with tempfile.TemporaryDirectory() as temp, chdir(temp):
        mlflow.set_tracking_uri(f"sqlite:///{temp}/tracking.db")
        experiment = log_comparison(report, directory)
        client = MlflowClient()
        runs = client.search_runs([experiment])
        assert len(runs) == len(expected_models)
        assert {r.data.params["model"] for r in runs} == expected_models
        for run in runs:
            assert run.info.status == "FINISHED"
            name = run.data.params["model"]
            selected = name == report["selected"]
            expected = report["models"][name]
            for split in splits:
                assert run.data.metrics[f"{split}_macro_f1"] == expected[split]["macro_f1"]
            files = {a.path for a in client.list_artifacts(run.info.run_id)}
            assert "evaluation.json" in files
            assert ("model.joblib" in files) == selected
            if selected:
                path = client.download_artifacts(run.info.run_id, "model.joblib")
                with open(path, "rb") as file:
                    assert hashlib.file_digest(file, "sha256").hexdigest() == report["model_sha256"]
        print(f"Verified {len(runs)} MLflow runs and the exported model checksum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-stage", action="store_true")
    if parser.parse_args().two_stage:
        from wellmonitor.two_stage import DESTINATION, PAIRS
        check(DESTINATION, {"baseline", "joint", *PAIRS}, ("validation", "test", "fresh", "flow"))
    else:
        check(ARTIFACTS, set(FULL), ("validation", "test"))
        check(ARTIFACTS / "robustness", set(FULL + VARIANTS),
              ("validation", "validation_outage", "test"))
