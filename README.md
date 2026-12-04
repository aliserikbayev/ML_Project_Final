# Intelligent Oil Well Monitoring and Early Anomaly Detection System

**KBTU Machine Learning Final · Sanzhar Sarkyt and Ali Serikbayev**

This service replays sensor readings from an oil well, scores its recent operating behavior and opens an incident when the anomaly score crosses a threshold. Each alert reports the threshold, the most likely event among the modeled types, and the sensor evidence behind the classifier’s choice.

## Part 1 · Methodology

[![Methodological figure showing offline training and the monitoring service](docs/methodology.png)](docs/methodology.pdf)

[Download the one-page PDF](docs/methodology.pdf). The figure describes the final project design. The working baseline covers normal operation, spurious downhole safety valve closure and flow instability. The wider event set and the XGBoost, CatBoost and LSTM comparisons are planned.

## Run the end-to-end demo

With Docker and Compose v2 installed, run these commands from the repository root. The preparation job downloads the 40 files in the manifest, verifies their Git blob hashes, trains the models and writes the fitted bundle and test metrics to `artifacts/`. It uses the same Python image as the API.

```bash
docker compose build api
docker compose run --rm prepare
docker compose up -d --wait api grafana
docker compose exec api python -m wellmonitor.replay --stream exam-demo
```

Open the **Grafana URL printed by the replay**. It selects that stream and the recording’s historical time range. The dashboard shows well pressure, anomaly score against threshold, and the stored alerts with their explanations. The HTTP response also contains each scored window’s prediction. For the defense, use `--pace 0.1 --stream defense-live` to send one reading at a time. A replay with default settings sends ordered batches for speed. Repeating the same stream, recording and batch boundaries returns the original results.

Explore the API at [localhost:8000/docs](http://localhost:8000/docs). The local demo binds HTTP ports to loopback and provisions a read-only PostgreSQL account for the dashboard. Stop the stack with `docker compose down`. Its database volume persists across restarts.

### Lightweight local run

The API also runs with SQLite. With Python 3.12+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m wellmonitor.data
python -m wellmonitor.train
python -m uvicorn wellmonitor.api:app
```

In a second terminal, activate the same environment and run `python -m wellmonitor.replay --stream local-demo`. Read stored alerts at `http://localhost:8000/streams/local-demo/alerts`. The Grafana dashboard uses the Compose PostgreSQL deployment. To log models and metrics to MLflow, install `mlflow`, set `MLFLOW_TRACKING_URI` and run `python -m wellmonitor.train --mlflow`.

## Data and evaluation

The [manifest](data/manifest.csv) pins 40 real Parquet recordings from [Petrobras 3W 2.0.0](https://github.com/petrobras/3W/tree/227fce3b88b5374db806ad965d4dabb56fa97d37). The baseline takes up to the first two filenames per well and included event type from wells 1–14. There are 10 training wells (27 records), two validation wells (six records) and two test wells (seven records). A physical well occurs in one split. With an existing checkout, use `python -m wellmonitor.data --source /path/to/3W`. The upstream dataset is licensed under CC BY 4.0. [Dataset article and attribution](https://doi.org/10.1038/s41597-026-07225-z).

1. Keep the first reading per 10-second UTC bin. Compute mean, range, slope and coverage for six pressure, temperature, gas-lift flow and choke channels over six consecutive bins. A gap starts a new window. The same transform runs offline and in the API. Ground-truth labels are used only for training and evaluation.
2. Fit a median imputer on training windows, Isolation Forest on normal windows, and Random Forest on labeled abnormal windows. Map transient label 102 to event 2 for classification and retain the original phase labels for timing. Select the anomaly threshold by maximum binary window F1 on validation wells.
3. On the first threshold crossing, record the score and threshold. For the event classifier, compute exact grouped Shapley contributions by comparing all 64 combinations of the six sensor groups to their normal-training reference. The alert reports positive contributions in probability points, sensor means, and observed changes within the well’s current window where available. These attributions describe the classifier’s output, and engineers interpret the physical cause.
4. Score held-out recordings in chronological order. Count a detection when a **new** alert opens during labeled abnormal operation. Measure delay from the first labeled abnormal sample. Calculate lead time only for recordings with a labeled transition and an established phase. Count false alert openings during labeled normal operation per observed normal well-hour. Times use the 10-second sampling grid.

### First held-out results

| Measure | Result |
|---|---:|
| Scored, labeled test windows | 5,269 |
| Anomaly average precision (AP) | 0.880 |
| Macro-F1 over normal and both event classes | 0.262 |
| Recordings with a new alert during the labeled event | 2 of 5 |
| False alert openings per normal well-hour | 0.713 (4 in 5.61 hours) |
| Labeled normal windows classified as normal | 5 of 2,019 |

Only two wells contribute to these results. The model often remains in alarm through normal operation, which explains how it can have few new false alert openings and very low normal recall at the same time. The default valve-closure replay opens its alert in an unlabeled prefix and stays active into the event. It demonstrates the software and the explanation, and earns **no early-detection credit**. The two detected flow-instability recordings had delays of 130 and 3,020 seconds from their first labeled event sample. This run establishes no positive early-warning lead time. [Per-class metrics and event timings](docs/baseline-metrics.json).

## API and verification

| Endpoint | Purpose |
|---|---|
| `GET /health` | Reports the SHA-256 of the loaded model bundle. |
| `POST /streams/{stream}/batches/{batch}` | Accepts a well ID and 1–500 readings in increasing UTC Unix seconds. Returns predictions and newly opened alerts. |
| `GET /streams/{stream}/alerts?after=<unix-seconds>` | Returns up to 200 stored alerts after the timestamp, ordered oldest first. |

A request can contain a single reading, for example `{"well":"WELL-00010","readings":[{"ts":1513620091,"sensors":{"P-PDG":12000000,"T-TPT":55.2}}]}`. Missing sensors may be omitted or encoded as null. Each stream belongs to one well and model version. Reusing a batch ID with identical data is safe. A conflicting retry or overlapping timestamp receives HTTP 409. A valid continuous window is required before a prediction appears.

Run `pip install pytest httpx` and `python -m pytest -q` for the regression tests. CI additionally trains on the pinned recordings, replays through the PostgreSQL-backed API, and queries the stored alerts through Grafana.
