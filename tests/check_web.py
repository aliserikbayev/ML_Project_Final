"""Run with python tests/check_web.py after training. No live database writes."""
import json
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parents[1]
report = json.loads((root / "artifacts/metrics.json").read_text())
selected = report["selected"]
test = report["models"][selected]["test"]


def run(model):
    def health(url, *args, **kwargs):
        if str(url).endswith("/health"):
            return BytesIO(json.dumps({"status": "ready", "model": model}).encode())
        raise AssertionError("Unexpected API request")
    with patch("urllib.request.urlopen", side_effect=health):
        page = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=30).run()
        assert not page.exception, page.exception
        page.sidebar.radio[0].set_value("Model performance").run()
        assert not page.exception, page.exception
        if model == report["model_sha256"]:
            assert len(page.metric) == 4
            assert page.metric[0].value == f"{test['event_records']-test['missed_events']} / {test['event_records']}"
            assert len(page.get("plotly_chart")) == 1
        else:
            assert not page.metric
            assert any("evaluation file match" in w.value for w in page.warning)
        page.sidebar.radio[0].set_value("Preview").run()
        assert not page.exception, page.exception
        assert len(page.get("plotly_chart")) == 1


run(report["model_sha256"])
run("a-different-model")
print("Verified matched and stale reports plus synthetic preview")
