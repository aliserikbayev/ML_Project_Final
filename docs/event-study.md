# Detecting events on additional Petrobras recordings

This study asks whether a larger training set and a threshold chosen for incident detection help the monitor recognize developing faults. It runs separately from the [standard demo](../README.md#run-the-monitoring-demo) and the [sensor outage experiment](sensor-outages.md).

## Data and independence

| Group | Original recordings | Additions | Purpose |
|---|---:|---:|---|
| Training | 86 | 123 | Fit new models on 209 recordings from 27 wells |
| Validation | 20 | 39 | Choose the model and threshold on 59 recordings from six wells |
| Original test | 36 | 0 | Compare against the earlier results on seven wells |
| New test | 0 | 63 | Measure performance on unused recordings from five of those seven wells |

The [additional manifest](../data/event_additions.csv) extends the [original manifest](../data/manifest.csv) at the same Petrobras 3W release. Each well keeps its original split. For each well and event type, sort the unused real files by name and select up to 12 evenly spaced files. For a group of size `n` with `k = min(12, n)`, use zero-based indices `floor((i + 0.5) * n / k)` for `i = 0, ..., k - 1`. Both manifests pin upstream Git blob IDs.

The new test files are previously unused recordings from wells seen in earlier evaluations. They include files for normal operation, flow instability, rapid productivity loss, production choke scaling and service-line hydrate. The labels actually present after sampling determine the evaluation. For each well, exclude an entire new file if it shares a 10-second time bin with an original test file or a previously accepted new file. The results list any exclusions.

There are no new wells. Many recordings share a well and operating conditions. Counts of recordings and windows do not measure the number of independent wells. Comparing scores across the two test groups can also be misleading because they cover different labels. Compare models within each group.

## What changes

| Run | Training | Threshold calibration |
|---|---|---|
| `baseline` | Original CatBoost | Original validation wells and files, window macro-F1 |
| `window_only` | Expanded CatBoost | Expanded validation files, window macro-F1 |
| `catboost` | Same expanded CatBoost | Event and window measures |
| `random_forest` | Expanded Random Forest | Event and window measures |
| `xgboost` | Expanded XGBoost | Event and window measures |

Compare `window_only` with `catboost` to isolate the effect of the threshold on an identical fitted estimator. The difference between `baseline` and `window_only` includes both more training data and more calibration data. Only the final three rows compete for the experimental model. The original model remains the default.

### Selection rule

Each threshold candidate comes from the upper tail of normal validation scores. The study evaluates each quantile and the value immediately above it to account for ties. A threshold must meet both conditions.

- At most 10% of scored normal validation windows can be in alarm.
- New false alarms per normal validation hour cannot exceed the baseline rate on the same expanded validation files.

Each eligible threshold gets the mean of four equally weighted scores.

1. **Detection** measures the fraction of labeled event recordings with a new alarm during the event.
2. **Correct type** measures the fraction where at least one new alarm identifies the true event type.
3. **Early warning** measures the fraction with a new alarm during the labeled transition, before the established phase. Only recordings with both phases in order are eligible. This measures detection after onset.
4. **Window macro-F1** averages F1 across all supported labels, including normal operation.

For the first three scores, calculate each rate by event type, then average the supported types equally. This prevents the many flow instability files from dominating selection. The report also shows raw recording counts for readability. Ties favor fewer false alarms per normal hour, then less normal time in alarm, then the higher threshold. The study locks the winner before reading either test set. A continuing alarm from before a fault gets no credit.

## Reproduce the study

From the repository root, with Docker Compose v2 installed, run the following commands. The study has its own model directory.

```bash
docker compose build api
docker compose run --rm prepare python -m wellmonitor.data --expanded
docker compose run --rm prepare python -m wellmonitor.event_study
cat artifacts/events/results.md
```

For a local Python run, install `requirements-full.txt`, then run `python -m wellmonitor.data --expanded` and `python -m wellmonitor.event_study`. The study uses tree models and does not require PyTorch. With MLflow installed, add `--mlflow` to the study command.

The GitHub Actions **event-study** job publishes the comparison as a job summary and an **event-comparison** artifact. The local `artifacts/events/metrics.json` includes validation threshold searches, model scores, confusion matrices, timing for each event, omitted files and the selected model checksum. The fresh replay check compares all new window scores, classifications and alert openings with the FastAPI service.

## Inspect a prediction

Switch the API to the experimental directory and list the new test recordings. Use `--record` with a listed path to inspect any success or miss. The demo selects a detected example after evaluation and prints the Grafana link. An alert includes its threshold, sensor contributions and any missing readings.

```bash
MONITOR_ARTIFACTS=./artifacts/events docker compose up -d --wait api grafana
docker compose exec api python -m wellmonitor.replay --fresh --list
docker compose exec api python -m wellmonitor.replay --fresh --demo
```

To restore the original model after running the standard preparation job, run `docker compose up -d --wait api grafana` without the override. Start a new stream after switching models.
