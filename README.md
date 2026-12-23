# Intelligent Oil Well Monitoring and Early Anomaly Detection System

**KBTU Machine Learning Final · Sanzhar Sarkyt and Ali Serikbayev**

This service replays sensor readings from an oil well, scores its recent operating behavior and opens an incident when the anomaly score crosses a threshold. Each alert reports the threshold, the most likely event among the modeled types, and the sensor evidence behind the classifier’s choice.

## Part 1 · Methodology

[![Methodological figure showing offline training and the monitoring service](docs/methodology.png)](docs/methodology.pdf)

[Download the one-page methodology PDF](docs/methodology.pdf) · [Benchmark results and limitations](docs/benchmark.md) · [Pinned recording list](data/manifest.csv)

The benchmark covers normal operation and nine Petrobras 3W event types. It compares five approaches on the same wells, calibrates an alarm threshold for each on validation data, then serves the validation winner. The original three-class experiment remains available in the [first milestone](https://github.com/aliserikbayev/ML_Project_Final/tree/1406ceaa37e4ab6a75db999b232e7ffc8e6d2896).

**Current result.** CatBoost opened a new alarm during 13 of 27 labeled events on the seven held-out wells and identified the correct type in six. Test macro-F1 was 0.087 across all ten classes. The replay demonstrates the monitoring workflow. The low recall for most event types limits its use on unfamiliar wells.

**Sensor outage experiment.** [Compare all eight candidates](docs/sensor-outages.md) with and without the P-TPT pressure signal. The experimental winner flagged fewer normal windows but detected only four of 27 events. The default demo keeps the original model. You can use `--without-ptpt` during replay to simulate the outage with either model.

**Early warning experiment.** [Compare event detection on new recordings](docs/event-study.md). This separate study expands training to 209 recordings and checks for overlapping time bins before scoring unused recordings. It keeps the demo model and the sensor outage experiment intact.

**Two-stage experiment.** [Replay the anomaly detector and event classifier](docs/two-stage.md) to see why a window triggered an alert and why the model favored a particular event. The study compares readings with each well’s recent history. It writes a separate model and leaves the exam demo unchanged.

**Well-level audit.** [Compare five CatBoost settings and inspect the confusion matrices](docs/well-audit.md). The validation choice opened one more early warning but raised 104 additional false alarms on the original test wells. The deployed model stays unchanged.

## Run the monitoring demo

Use Docker with Compose v2 from the repository root. The first command builds a CPU image. The preparation job verifies 142 public recordings, fits the models and writes `artifacts/model.joblib` and `artifacts/metrics.json`. Training and serving use the same packages. Rebuild and retrain when upgrading from the first milestone.

```bash
docker compose build api
docker compose run --rm prepare
docker compose up -d --wait api grafana
docker compose exec api python -m wellmonitor.replay --demo
```

Open the **Grafana link printed by the replay** to see the historical time range, pressure traces, anomaly score, threshold and incident explanations. The HTTP API documentation is at [localhost:8000/docs](http://localhost:8000/docs). The dashboard uses a read-only PostgreSQL account. Run `docker compose down` to stop the services. The database volume persists.

The demo deliberately chooses a test recording with an alarm after evaluation. It prefers a correctly typed opening, then an early one. The service receives only readings available up to each prediction. For a live demonstration, run the following commands and choose a recording with `--record` to inspect a specific success or failure.

```bash
docker compose exec api python -m wellmonitor.replay --list
docker compose exec api python -m wellmonitor.replay --demo --pace 0.1
```

Without a pace the script posts ordered batches of 200 readings. With a pace it posts one reading per request and waits that many seconds. Each run prints a new stream ID. Pass `--stream` to reuse an ID for a retry with the same recording and batch size. Use a fresh ID after retraining.

## Lightweight local run

This route compares Isolation Forest plus Random Forest against a single Random Forest, and uses SQLite for local storage. Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m wellmonitor.data
python -m wellmonitor.train
python -m uvicorn wellmonitor.api:app
```

Activate the same environment in a second terminal. Run `python -m wellmonitor.replay --demo --stream local-demo` and read [the stored alerts](http://localhost:8000/streams/local-demo/alerts). Grafana runs in the Compose deployment.

For all five candidates on Linux x86-64, install the additional packages in the same environment. Add `--mlflow` to training to log a run per candidate, including validation and test metrics, the evaluation JSON and the selected model. Set `MLFLOW_TRACKING_URI` to your tracking server. Then restart the API to load the new model.

```bash
pip install -r requirements-full.txt 'mlflow>=3,<4'
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m wellmonitor.train --full --mlflow
```

## Data and methodology

The [manifest](data/manifest.csv) pins real records from [Petrobras 3W 2.0.0](https://github.com/petrobras/3W/tree/227fce3b88b5374db806ad965d4dabb56fa97d37). Each download is checked against its upstream Git blob ID. With a local checkout use `python -m wellmonitor.data --source /path/to/3W`. Petrobras publishes the data under CC BY 4.0. [Dataset article](https://doi.org/10.1038/s41597-026-07225-z)

1. **Group by well.** Keep up to three recordings per well and event type, sorted by upstream filename. Fit preprocessing on training wells. Sample at most 1,800 labeled windows per training recording using seed 42. Score every usable validation and test window. Exclude unknown labels from metrics.
2. **Build time windows.** Take the first reading in each 10-second UTC bin. A gap resets the window. After six consecutive bins, derive the mean, range, slope and coverage of each of six sensors. The trees also use relative variation, shift, movement and reversal rate over up to 60 bins. The LSTM receives six ordered readings and their observation masks. Labels, filenames and well IDs stay outside the model inputs.
3. **Compare candidates.** Isolation Forest scores deviations from normal and a separate Random Forest assigns the event type. The supervised candidates use one minus the predicted probability of normal operation as the alarm score. Above the threshold, choose the highest-scoring abnormal class. The comparison includes Random Forest, XGBoost, CatBoost and a CPU LSTM.
4. **Select before testing.** For each model, compare threshold candidates from the upper tail of normal validation scores. Maximize validation macro-F1 subject to at most 10% of normal validation windows in alarm. Break model ties by lower normal alarm time. The test recordings enter the pipeline after selection.
5. **Explain each alert.** The alert gives its score and threshold. It also shows the measured sensor changes and the strongest positive contributions to the suggested event probability. The system computes exact grouped Shapley values across all 64 sensor combinations relative to a median normal-training reference. Missing inputs can influence those contributions. Engineers assess the physical cause.

## API and verification

| Endpoint | Purpose |
|---|---|
| `GET /health` | Reports the SHA-256 of the loaded model bundle. |
| `POST /streams/{stream}/batches/{batch}` | Accepts a well ID and 1–500 readings in increasing UTC Unix seconds. Returns predictions and newly opened alerts. |
| `GET /streams/{stream}/alerts?after=<unix-seconds>` | Returns up to 200 stored alerts after the timestamp, ordered oldest first. |

A request can contain a single reading, for example `{"well":"WELL-00010","readings":[{"ts":1513620091,"sensors":{"P-PDG":12000000,"T-TPT":55.2}}]}`. Missing sensors may be omitted or encoded as null. Each stream belongs to one well and model version. Reusing a batch ID with identical data is safe. A conflicting retry or overlapping timestamp receives HTTP 409. A valid continuous window is required before a prediction appears.

Run `pip install pytest httpx` and `python -m pytest -q` for the regression tests. CI additionally trains on the pinned recordings, checks MLflow and model checksums for both training modes, verifies that experimental training leaves the default files intact, replays original and outage data through the PostgreSQL-backed API, and queries stored alerts through Grafana.
