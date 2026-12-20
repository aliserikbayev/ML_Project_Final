# Petrobras 3W benchmark

**CatBoost** achieved the highest validation macro-F1. The selected model opened an alarm during 13 of 27 labeled test events. In 6 recordings at least one opening also identified the right event type. The model flagged **2.24%** of the scored normal test windows.

[Reproduction run](https://github.com/aliserikbayev/ML_Project_Final/actions/runs/50604523991) · [Recorded metrics](benchmark-summary.json) · [Dataset manifest](../data/manifest.csv)

## Model comparison

Every candidate used the same well assignments. The validation threshold search limited the share of normal validation windows in alarm to 10%. The ranking uses validation macro-F1 across classes with labeled support. Test results include all supported test classes and had no role in selection. Average precision (AP) measures how well anomaly scores rank abnormal windows.

| Model | Validation macro-F1 | Validation normal time in alarm | Test macro-F1 | Test AP | Test normal time in alarm | Events with new alert | Correctly typed events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 0.353 | 5.0% | 0.087 | 0.736 | 2.2% | 13/27 | 6/27 |
| Random Forest | 0.289 | 7.5% | 0.071 | 0.748 | 1.9% | 15/27 | 4/27 |
| LSTM | 0.234 | 7.5% | 0.045 | 0.744 | 16.1% | 7/27 | 0/27 |
| XGBoost | 0.221 | 1.0% | 0.129 | 0.663 | 0.3% | 9/27 | 2/27 |
| Isolation Forest + Random Forest | 0.190 | 0.0% | 0.086 | 0.719 | 0.2% | 6/27 | 1/27 |

XGBoost had the highest test macro-F1 (0.129). CatBoost remains the deployed model because selection was complete before testing. Its test AP of 0.736 is close to the fraction of abnormal windows (242,512 of 328,318, or 0.739), the AP of a constant score. This run gives little evidence that the model can reliably rank anomalies on new wells.

## What the selected model detected

Well counts refer to each recording’s event category. Event recordings may also contain labeled normal periods. Precision, recall and F1 use scored test windows. A class with zero predictions receives zero precision.

| ID | Condition | Train wells | Validation wells | Test wells | Test windows | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Normal operation | 5 | 2 | 2 | 85806 | 0.2598 | 0.9776 | 0.4105 |
| 1 | Abrupt increase in water and sediment | 1 | 1 | 1 | 1446 | 0.0000 | 0.0000 | 0.0000 |
| 2 | Downhole safety valve closure | 5 | 1 | 1 | 390 | 0.3086 | 0.8205 | 0.4485 |
| 3 | Severe slugging | 1 | 0 | 1 | 1798 | 0.0000 | 0.0000 | 0.0000 |
| 4 | Flow instability | 3 | 1 | 3 | 6428 | 0.0690 | 0.0003 | 0.0006 |
| 5 | Rapid productivity loss | 1 | 1 | 1 | 20989 | 0.0000 | 0.0000 | 0.0000 |
| 6 | Quick restriction in production choke | 1 | 0 | 1 | 248 | 0.0000 | 0.0000 | 0.0000 |
| 7 | Scaling in production choke | 3 | 1 | 2 | 120006 | 0.0254 | 0.0006 | 0.0011 |
| 8 | Hydrate in production line | 7 | 1 | 1 | 89888 | 0.5864 | 0.0047 | 0.0094 |
| 9 | Hydrate in service line | 10 | 2 | 3 | 1319 | 0.0000 | 0.0000 | 0.0000 |

Severe slugging and quick choke restriction each occur on only two real wells in this release. One well supplies training examples and the other supplies test examples for each of these classes. The four validation files for service-line hydrate (class 9) also produced no scorable positive windows. Validation macro-F1 therefore covers seven labels, excluding classes 3, 6 and 9. Test macro-F1 covers all ten. Many event types have only one test well, so the number of windows overstates the independent evidence.

CatBoost classified 320 of 390 downhole valve closure windows correctly, compared with only 2 of 6,428 flow instability windows. A single correctly typed alert can be useful to an operator even if classification over the rest of the recording is poor.

## Alarm timing

The test set has six normal recordings and 30 filed under an event type. Three class 9 recordings from WELL-00010 have no matching abnormal label on the sampled timeline. That leaves 27 eligible event recordings. The window metrics still include all scored windows with known labels.

The selected threshold was 0.427451. The model opened 82 false alarms during 238.35 scored normal well-hours (0.34 per hour). Count and duration capture different failure modes. One long alarm contributes one opening and many flagged windows.

Of 9 recordings with both a labeled transition and an established phase, 5 had a new alarm during the transition. An alarm already active before an event gets no detection credit. A positive lead is the number of seconds from the first valid alarm until the established phase. Negative lead indicates a late alarm. A correct type means at least one new alarm during that event matched the true class.

| Recording | Event ID | Delay from labeled onset (s) | Lead to established phase (s) | Correct type |
| --- | ---: | ---: | ---: | ---: |
| WELL-00001_20140124083303 | 1 | Missed | — | No |
| WELL-00010_20171218180131 | 2 | 50 | 2110 | Yes |
| WELL-00020_20140314144539 | 5 | 86250 | 51280 | No |
| WELL-00020_20140317130658 | 5 | 460 | 30700 | No |
| WELL-00004_20171031171509 | 6 | Missed | — | No |
| WELL-00004_20171031181500 | 6 | Missed | — | No |
| WELL-00004_20171031184839 | 6 | Missed | — | No |
| WELL-00001_20170226130146 | 7 | 6480 | 31860 | Yes |
| WELL-00026_20160601130000 | 8 | 5830 | 150600 | Yes |

Timing uses the first sampled abnormal label, which may be the start of an already abnormal recording. These measurements describe detection within the observed event, including its developing phase. No claim of prediction before onset follows from them.

### Example from the replay

On 18 December 2017, WELL-00010 first showed a labeled valve closure transition at 20:40:00 UTC. The system opened a correctly typed alarm at 20:40:50. The established phase began at 21:16:00. The alarm came **50 seconds after onset** and **35 minutes 10 seconds before the established phase**. Two earlier openings at 18:48 and 18:49 fall outside the labeled event and receive no credit.

The anomaly score reached 0.7591 against a threshold of 0.4275. T-TPT averaged 56.78 °C against a normal training reference of 70.03 °C and fell 3.964 °C within the window. Its features added 36.9 percentage points to the model’s valve closure probability relative to the reference. The missing ABER-CKP reading also contributed 14.6 points. These contributions explain the classifier’s choice. Establishing a physical cause requires independent evidence.

## Recording coverage and missing data

| Split | Wells | Recordings | Labeled windows used |
| --- | ---: | ---: | ---: |
| train | 27 | 86 | 111848 |
| validation | 6 | 20 | 95600 |
| test | 7 | 36 | 328318 |

Missing share of sampled readings by sensor before imputation

| Sensor | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| P-PDG | 22.3% | 47.8% | 43.8% |
| P-TPT | 1.0% | 8.7% | 81.8% |
| P-MON-CKP | 4.3% | 0.1% | 0.0% |
| T-TPT | 9.3% | 40.3% | 54.4% |
| QGL | 21.2% | 9.5% | 46.3% |
| ABER-CKP | 33.8% | 55.4% | 58.6% |

P-TPT is missing in 1.0% of training readings and 81.8% of test readings. A useful next experiment is to withhold P-TPT during training and compare performance on validation wells, then check robustness under simulated sensor outages. The current test set has already informed this hypothesis, so a fresh evaluation would need other wells.

Unknown labels are excluded from window metrics. Missing readings stay visible through coverage or observation masks. Absolute sensor values of 10¹⁵ or higher are treated as missing to handle overflow-scale placeholders. This numeric guard is separate from the learned alarm threshold.

## Reproduction

Run the [Docker instructions](../README.md#run-the-monitoring-demo) in a clean checkout. The [recorded check](https://github.com/aliserikbayev/ML_Project_Final/actions/runs/50604523991) compared 341,125 offline and API predictions, including windows without labels. All event decisions agreed and scores matched within numerical tolerance. The comparison file in the run artifacts contains every model’s confusion matrices, per-class metrics and event timing. The first milestone used different wells and only three classes. Compare candidates within this table to measure the effect of model choice.
