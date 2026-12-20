# How well does the model handle a missing pressure signal?

**Keep the original CatBoost model for the demo.** It detected 13 of 27 events and identified the right type in six. Removing P-TPT features reduced the share of normal windows in alarm from 2.24% to 0.62%, but the model detected only four events and identified one correctly.

CatBoost without P-TPT had the highest worst-case validation macro-F1 among the eligible models. Its score was 0.368 on the original validation readings and 0.368 with P-TPT removed. Both scenarios used a threshold of 0.714975.

[Recorded run](https://github.com/aliserikbayev/ML_Project_Final/actions/runs/50607371653) · [Metrics](sensor-results.json) · [Original five-model benchmark](benchmark.md)

## Why test this sensor?

The earlier experiment found that P-TPT was missing in about 1.0% of training readings and 81.8% of test readings. That difference motivated this experiment. The seven test wells are the same ones used previously, so the test comparison is exploratory. The two validation scenarios also share the same six wells.

## Selection on validation wells

1. Fit each candidate on the same 27 training wells. Fit imputation medians and the explanation reference on the original training windows.
2. Tune one threshold per model on ordinary validation data with a 10% limit on normal windows in alarm. Keep the threshold fixed for all later measurements.
3. Remove P-TPT from every validation recording before computing windows. Rebuild coverage, missing-value masks and summaries. Both scenarios contain 95,600 scored labeled windows across seven labels.
4. Eliminate models that exceed the 10% limit in either scenario. Rank the rest by the lower macro-F1 across the two scenarios. Break ties by higher ordinary validation macro-F1, then lower worst-case normal alarm fraction. Lock the model before evaluating test recordings.

| Candidate | Original F1 | Outage F1 | Original normal alarm | Outage normal alarm | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CatBoost without P-TPT** | 0.368 | 0.368 | 0.00% | 0.00% | Yes |
| CatBoost with sensor masking | 0.364 | 0.409 | 2.41% | 5.64% | Yes |
| CatBoost (baseline) | 0.353 | 0.430 | 5.00% | 1.36% | Yes |
| Random Forest | 0.289 | 0.311 | 7.50% | 1.96% | Yes |
| CatBoost with changes and masking | 0.252 | 0.248 | 7.35% | 3.97% | Yes |
| XGBoost | 0.221 | 0.211 | 0.98% | 0.00% | Yes |
| Isolation Forest + Random Forest | 0.190 | 0.154 | 0.00% | 0.00% | Yes |
| LSTM | 0.235 | 0.099 | 7.50% | 47.84% | No |

All F1 scores are macro averages across supported classes. Normal alarm percentages measure the share of scored normal windows in alarm. Eligibility uses the unrounded figures.

### Three new CatBoost variants

- **Without P-TPT** removes all eight P-TPT features from the classifier. The window eligibility checks still apply to the input stream.
- **Sensor masking** adds at most one extra copy of each training window. It hides P-TPT and independently hides each other sensor with probability 0.30 using seed 42. Each hidden group gets zero coverage and missing statistics. Copies must lose a current reading, retain a current reading and keep at least two observations of one sensor.
- **Changes and masking** uses the same masked copies and drops mean levels and coverage features. It retains ranges, slopes and four measures of recent variation and movement.

## Results on the seven test wells

| Candidate | Macro-F1 | Average precision | Normal alarm | Events detected | Correct type | Early alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost without P-TPT** | 0.093 | 0.725 | 0.62% | 4/27 | 1/27 | 4/9 |
| CatBoost with sensor masking | 0.157 | 0.802 | 31.18% | 13/27 | 4/27 | 2/9 |
| CatBoost (baseline) | 0.087 | 0.736 | 2.24% | 13/27 | 6/27 | 5/9 |
| Random Forest | 0.071 | 0.748 | 1.94% | 15/27 | 4/27 | 7/9 |
| CatBoost with changes and masking | 0.066 | 0.716 | 2.47% | 9/27 | 1/27 | 4/9 |
| XGBoost | 0.129 | 0.663 | 0.34% | 9/27 | 2/27 | 5/9 |
| Isolation Forest + Random Forest | 0.086 | 0.719 | 0.18% | 6/27 | 1/27 | 1/9 |
| LSTM | 0.087 | 0.763 | 76.42% | 7/27 | 1/27 | 2/9 |

A detection requires a new alarm during a labeled event. A correct type requires at least one such alarm with a matching label. Early alerts are counted only in recordings with both a labeled transition and a later established phase. Only nine recordings meet that criterion.

### Why the default stays unchanged

The classifier trained without P-TPT raised test macro-F1 from 0.087 to 0.093. The gain came from better F1 for normal operation and valve closures. It missed 23 of 27 events and opened 49 false alarms in 238.35 normal well-hours, compared with 14 misses and 82 false alarms for the baseline. In an early-warning project, the nine additional misses outweigh the small improvement in window classification.

The masked model achieved the highest test macro-F1 (0.157), but it flagged 31.18% of normal test windows and opened 450 false alarms. It identified the right event type in four recordings, compared with six for the baseline. Choosing a model based on this test table would compromise future evaluation.

Removing P-TPT alone did not solve the generalization problem. A follow-up experiment should measure incident recall alongside macro-F1 during development and use additional recordings for an independent check. The existing split has no validation examples for severe slugging, quick production choke restriction or service-line hydrate.

## Reproduce the comparison

Run the [Docker demo](../README.md#run-the-monitoring-demo) first to download and verify the data. Then run the extra comparison from the repository root.

```bash
docker compose run --rm prepare python -m wellmonitor.train --robust
```

The experiment writes `artifacts/robustness/model.joblib` and `artifacts/robustness/metrics.json` with full confusion matrices, per-class scores and individual alert timings. The `--full` flag alone preserves the previous five-model experiment. With MLflow installed, add `--mlflow` to save each run. The LSTM results can vary across CPU environments.

The standard demo still serves the five-model benchmark winner. To serve the experiment locally, switch the API to the separate model directory. Replay the same recording twice using fresh stream IDs. The second replay prints the number of P-TPT readings removed. If the file already lacks P-TPT, the count will be zero.

```bash
MONITOR_ARTIFACTS=./artifacts/robustness docker compose up -d --wait api grafana
docker compose exec api python -m wellmonitor.replay --demo
docker compose exec api python -m wellmonitor.replay --demo --without-ptpt
```

Run `docker compose up -d --wait api grafana` without the override to restore the default model. Use a new stream ID after switching models.

Alert explanations distinguish sensors with no readings in the latest six samples from sensors whose features the classifier excludes. A missing sensor can still influence a score through imputation, coverage or older context. The explanation describes model behavior and cannot establish a physical cause.
