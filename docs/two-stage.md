# Two-stage well monitoring

The experiment separates two questions. Is the well behaving abnormally? If it is, which of the nine events best matches the readings? Each alert shows the evidence behind both decisions.

```mermaid
flowchart TD
    A[Ordered readings for one well] --> B[Six-sample window]
    A --> C[Up to 54 earlier samples]
    B --> D[Changes relative to recent history]
    C --> D
    D --> E[Binary CatBoost detector]
    E --> F{Score reaches threshold?}
    F -->|No| G[Record normal operation]
    F -->|Yes| H[CatBoost event classifier]
    H --> I[Record suggested event]
    I -->|New alarm| J[Explain detection and event type]
    J --> K[Store alert and display in Grafana]
```

## What the models see

The service takes one observation per 10-second bin. It separates each well's stream and resets the rolling history when a bin is missing. The detector learns from all labeled training windows. The event classifier learns only from labeled abnormal windows, including developing events. The classifier receives a window at inference only when the detector score reaches the chosen threshold.

For each sensor, the current six readings are compared with up to 54 earlier readings in the same uninterrupted recording. The current window is excluded from that reference. The four new features are the difference between the current and earlier means, the latest reading minus the earlier mean, the current range, and the estimated change over 50 seconds. Each is divided by the earlier standard deviation, with a floor of `max(0.0001 × |earlier mean|, 1e-8)`. Values are clipped to the interval from −20 to 20. If fewer than six earlier readings are available for a sensor, these features remain missing until the model applies its training medians.

The local feature set combines those four features with relative variation, relative shift, relative step size and reversal rate. The combined set also uses the short-window mean, range, slope and coverage. The earlier mean itself is available in the explanation. Neither model receives file names, well identifiers or labels as inputs.

## Comparisons

| Run | Detector | Event classifier | Purpose |
|---|---|---|---|
| `baseline` | Original ten-class CatBoost | Same model | Reproduce the demo trained on 86 files |
| `joint` | Expanded ten-class CatBoost | Same model | Keep the expanded training set fixed |
| `split_control` | Existing features | Existing features | Separate the tasks without the new features |
| `local_detector` | Local features | Existing features | Normalize only the detector inputs |
| `local_both` | Local features | Local features | Normalize both models' inputs |
| `combined_both` | Combined features | Combined features | Retain absolute measurements alongside local changes |

The last three configurations compete for the experimental model. The first three remain controls. All expanded runs use the same 209 training and 59 validation files. Thresholds are chosen using the [event study rule](event-study.md#selection-rule). Equal weight goes to type-averaged event detection, correct typing, early warning and window macro-F1. On validation wells, at most 10% of normal windows may be flagged and the false alarm opening rate cannot exceed the original model's rate. Each model uses one fixed threshold across test groups.

## Evaluation

The original 36 test files and the 55 additional test files have appeared in earlier studies. The [flow holdout](../data/flow_holdout.csv) covers all 195 remaining files from the test wells. They consist of 78 normal recordings from WELL-00001 and 117 flow instability recordings from WELL-00001, WELL-00004 and WELL-00010.

The [first run](https://github.com/aliserikbayev/ML_Project_Final/actions/runs/50634396249) sampled 12 files per well and category at evenly spaced indices. Only four of 48 files passed the overlap check. The selected model missed both labeled flow events in those four files. The extended check keeps those 48 files first and appends the remaining 147 in upstream path order. It makes no change to development data, models, thresholds or selection criteria. The extended results include the four previously scored files. After model selection, the study excludes a file if it overlaps any earlier test file or an accepted flow file from the same well in a 10-second bin. Results report the retained files. This group alone cannot establish performance on new wells or all nine event types.

- **Anomaly recall** measures the fraction of abnormal windows detected, regardless of type.
- **Anomaly precision** measures the fraction of flagged windows that were abnormal.
- **Conditional type accuracy** measures correct labels among abnormal windows that passed the detector. Read it alongside recall because a conservative detector can miss many events.
- **Early alerts** require a new alarm during a labeled transition before the established phase. An unavailable result means no recordings had both phases in the required order.

## Run the experiment

From the repository root, use Docker Compose v2. These commands write to `artifacts/two_stage` and leave the standard model intact.

```bash
docker compose build api
docker compose run --rm prepare python -m wellmonitor.data --two-stage
docker compose run --rm prepare python -m wellmonitor.two_stage
cat artifacts/two_stage/results.md
MONITOR_ARTIFACTS=./artifacts/two_stage docker compose up -d --wait api grafana
docker compose exec api python -m wellmonitor.replay --demo
```

The last command selects a detected example after evaluation and prints its Grafana link. Add `--fresh` to replay the earlier event study or `--flow` for the separate flow check. Use `--flow --list` and then `--flow --record <path>` to inspect a specific file, including a miss. Run `docker compose up -d --wait api grafana` without the override to restore a previously prepared default model. Start a new stream when switching models.

For local training install `requirements-full.txt` and run the two Python modules directly. With MLflow installed, add `--mlflow` to the training command. GitHub Actions publishes `results.md` and `metrics.json` in the **two-stage-comparison** artifact. The JSON includes thresholds, rejected settings, per-recording alert timing, detection metrics, class confusion matrices and overlap exclusions.

## Reading an alert

The API's `attribution.detection` explains the anomaly score relative to a fixed reference from normal training windows. The top-level attribution explains the selected event score relative to a reference from abnormal training windows. The latter score is conditional on an anomaly and should not be read as the overall probability of that fault. Each explanation evaluates all 64 sensor combinations. Its six grouped Shapley contributions add to the difference between the reference and observed model scores.

The earlier well mean is a local measurement used for feature construction. The Shapley reference is a fixed training vector. Missing data can affect either model, and the explanation alone does not establish a physical cause.
