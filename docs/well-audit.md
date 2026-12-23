# Can balancing wells improve early warnings?

**Keep the deployed CatBoost model for the exam demo.** The new validation choice raised an early warning in six of nine test transitions, one more than the demo. Across all 27 events, it detected two fewer events and correctly identified two fewer types. In 238.35 normal well-hours it opened 104 extra false alerts. Neither model is ready to make unattended operational decisions.

![Detection, typing, early warnings and false alarms across five settings](audit-comparison.svg)

## Design

The [142 original Petrobras recordings](../data/manifest.csv) keep their existing split by well. The study uses the same sampling cap, seed, CatBoost settings, training-only medians and alert rules as the [benchmark](benchmark.md). It tests two changes in a factorial comparison. No well ID enters the model.

- **Weighting.** The original method assigns each class total weight proportional to the square root of its sampled window count. The new method keeps that total and shares it equally among wells contributing that class. Within each well and class all windows carry the same weight.
- **Features.** The original view has 48 features. The alternative has 60, retaining range, slope and recent dynamics and replacing absolute mean and coverage with changes relative to earlier well history. The prior excludes the current six readings and resets after gaps.
- **Controls.** `demo` reproduces the original window macro-F1 calibration. `retuned` holds the model fixed and applies the event objective. `equal_wells` changes weighting, `relative` changes features and `relative_equal` changes both. Each of these three also uses the event objective.

The [event objective](../wellmonitor/event_selection.py) equally weights type-averaged event detection, typing, early warnings and window macro-F1. Validation limits normal time in alarm to 10% and false openings per normal hour to the demo rate. The winner is locked on six validation wells before any test recordings are scored. All candidate results are shown. Previous work has used these seven test wells, so the comparison is exploratory.

| Model | Validation objective | Validation macro-F1 | Threshold | Test macro-F1 | Detected / 27 | Correct type / 27 | Early / 9 | False alerts per normal hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| demo | .4506 | .3525 | .4275 | .0870 | 13 | 6 | 5 | .344 |
| retuned | .4506 | .3525 | .4275 | .0870 | 13 | 6 | 5 | .344 |
| equal_wells | .4081 | .3657 | .4032 | .0459 | 11 | 2 | 5 | .327 |
| relative | .4174 | .2198 | .9624 | .0414 | 1 | 0 | 0 | .034 |
| **relative_equal** | **.5539** | .2156 | .7427 | .0558 | 11 | 4 | 6 | .780 |

The retuned control returned the same operating point to the displayed precision. Validation macro-F1 covers seven supported labels. Test macro-F1 covers all ten. An early warning requires a new opening after the labeled transition starts and before the established phase. The type can still be wrong. An alarm already open before the event receives no detection credit.

## What failed

**Typing deteriorated.** Of 242,512 abnormal test windows, the demo flagged 3,454 (1.42%) and labeled 816 of those correctly (23.62%). The validation choice flagged 4,877 (2.01%) and labeled only 140 of those correctly (2.87%). An event needs only one valid opening to count, so the fraction of events detected can substantially exceed window recall.

| Test event type | Records | Demo detected / typed | Validation choice detected / typed |
|---|---:|---:|---:|
| Water and sediment | 1 | 0 / 0 | 1 / 0 |
| Downhole safety valve closure | 1 | 1 / 1 | 1 / 1 |
| Severe slugging | 1 | 1 / 0 | 1 / 0 |
| Flow instability | 9 | 4 / 1 | 3 / 3 |
| Rapid productivity loss | 3 | 3 / 0 | 3 / 0 |
| Quick restriction | 3 | 0 / 0 | 1 / 0 |
| Production choke scaling | 4 | 1 / 1 | 1 / 0 |
| Hydrate in production line | 3 | 3 / 3 | 0 / 0 |
| Hydrate in service line | 2 | 0 / 0 | 0 / 0 |

Flow instability was typed correctly in three records compared with one for the demo. The new variant missed all three production-line hydrate events. Of its six early alerts, two came from event types with no correctly typed record in either model (water and sediment, quick restriction). Present detection time and classification separately.

![Row-normalized confusion matrices](audit-confusion.svg)

**Anomaly ranking was weak.** Average precision was .736 for the demo and .711 for the candidate. The constant-score reference was .739 because 73.86% of labeled test windows were abnormal. The chart is an interpolated precision envelope. AP uses unrounded predictions at all thresholds, so it cannot be read as the area under the simplified curves.

![Precision envelopes and class prevalence](audit-precision-recall.svg)

## Data audit

| Split | Files | Assigned wells | Wells with scorable known labels | Sampled rows | Repeated well and time bins |
|---|---:|---:|---:|---:|---:|
| Training | 86 | 27 | 26 | 674,835 | 5,264 |
| Validation | 20 | 6 | 6 | 102,889 | 1,969 |
| Test | 36 | 7 | 7 | 341,417 | 4,460 |

WELL-00008 contributed no usable labeled training window. WELL-00023 and WELL-00026 supplied 205,966 of 242,512 abnormal test windows (84.93%). Counting a ten-second bin again in a different file from the same well measures overlap within a split. The manifest prohibits a well from crossing splits. Matching bins need not have identical readings. The benchmark keeps overlaps for comparability.

Pressure P-TPT was missing in 1.0% of training readings and 81.8% of test readings. [Withholding it](sensor-outages.md) reduced detections to four events. In the [two-stage experiment](https://github.com/aliserikbayev/ML_Project_Final/actions/runs/50634396249/job/156240267180) the local detector opened fewer false alarms (32) but caught 11 events and typed three correctly on this same test cohort. That run used more training files. Its different validation cohort prevents direct comparison of selection scores.

**Next study.** Group overlapping recordings before splitting. Report separate per-well results, use multiple grouped development folds, and reserve new independent wells for final confirmation. Collect more examples of rare event types before optimizing a ten-class classifier further.

## Reproduction

Run from the repository root using the project's full dependencies, or use the existing Docker image after rebuilding. The following commands do not replace the served model. The audit reads the original data and writes only to `artifacts/well_audit/`.

```bash
docker compose build api
docker compose run --rm prepare python -m wellmonitor.data
docker compose run --rm prepare python -m wellmonitor.well_audit
docker compose run --rm prepare python -m wellmonitor.audit_verify
docker compose run --rm prepare python -m wellmonitor.audit_chart
```

The results include `metrics.json`, the validation-selected `model.joblib`, `checks.json` and three SVGs. The reference run verified the data files against the manifest. Repeating the run produced identical printed test metrics. For an inference check, the shortest test file with a correctly typed event was chosen **after** scoring. On WELL-00001_20170316110203, all 1,064 scored windows from 1,069 readings matched the service logic in batches of 200. All 45 opened alerts carried a reason and six sensor contributions. This is a software parity check. The 45 openings come from one file and do not represent 45 independent faults.
