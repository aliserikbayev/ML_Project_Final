"""Window metrics, false-alarm duration and episode openings on the original timeline."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, f1_score

from .data import EVENTS, STEP

MAX_NORMAL_ALARM = 0.10


def labels(raw):
    return raw.where(raw < 100, raw - 100)


def tune(actual, scores, candidates):
    """Choose a validation operating point. Include ties in the alarm decision."""
    normal_scores = scores[actual == 0]
    if not len(normal_scores):
        raise ValueError("Cannot calibrate without normal validation windows")
    grid = np.quantile(normal_scores, [0.90, 0.925, 0.95, 0.975, 0.99, 0.995, 1])
    # Also evaluate thresholds just above tied scores, including a no-alarm fallback.
    thresholds = np.unique(np.r_[grid, np.nextafter(grid, np.inf)])
    best = None
    for threshold in thresholds:
        burden = float(np.mean(normal_scores >= threshold))
        if burden > MAX_NORMAL_ALARM:
            continue
        predicted = np.where(scores >= threshold, candidates, 0)
        macro = f1_score(actual, predicted, labels=np.unique(actual), average="macro", zero_division=0)
        point = (float(macro), -burden, float(threshold))
        if best is None or point > best:
            best = point
    return best[2]


def event_metrics(row, raw, flags, predictions):
    """Count a new alert only at a rising edge, including across gaps in coverage."""
    contiguous = pd.Series(raw.index // STEP, index=raw.index).diff().eq(1)
    active = flags.reindex(raw.index, fill_value=False)
    opened = active & ~(active.shift(fill_value=False) & contiguous)
    false_openings = int((opened & raw.eq(0)).sum())
    event = int(row["event"])
    positive = labels(raw).eq(event)
    if event == 0 or not positive.any():
        return false_openings, None
    onset = raw.index[positive][0]
    hits = raw.index[opened & positive]
    correct = raw.index[opened & positive & predictions.reindex(raw.index).eq(event)]
    steady = raw.index[raw.eq(event)]
    transition = raw.index[raw.eq(100 + event)]
    eligible = bool(len(steady) and len(transition) and transition[0] < steady[0])
    return false_openings, dict(
        path=row["path"], event=event, first_alert_delay_s=int(hits[0] - onset) if len(hits) else None,
        correctly_typed_opening=bool(len(correct)), transition_observed=eligible,
        lead_to_established_s=int(steady[0] - hits[0]) if eligible and len(hits) else None,
    )


def summarize(records, scores, candidates, threshold):
    predicted = np.where(scores >= threshold, candidates, 0)
    actual = []
    timing = []
    false_openings = offset = 0
    for row, raw, index in records:
        end = offset + len(index)
        local = pd.Series(predicted[offset:end], index=index)
        actual.extend(labels(raw.reindex(index)).to_numpy())
        false, event = event_metrics(row, raw, local.ne(0), local)
        false_openings += false
        if event is not None:
            timing.append(event)
        offset = end
    if offset != len(scores):
        raise ValueError("Recording lengths do not match the prediction vector")
    actual = np.asarray(actual)
    known = np.isin(actual, list(EVENTS))
    y, pred = actual[known].astype(int), predicted[known]
    report = classification_report(y, pred, labels=list(EVENTS), output_dict=True, zero_division=0)
    hours = float((y == 0).sum() * STEP / 3600)
    normal_alarm = float(np.mean(pred[y == 0] != 0))
    return dict(
        scored_labeled_windows=len(y), threshold=float(threshold),
        supported_labels=[int(k) for k in np.unique(y)],
        anomaly_average_precision=float(average_precision_score(y != 0, scores[known])),
        macro_f1=float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)),
        per_class={str(k): report[str(k)] for k in EVENTS},
        confusion_matrix=confusion_matrix(y, pred, labels=list(EVENTS)).tolist(),
        normal_alarm_fraction=normal_alarm, false_alerts=false_openings, normal_well_hours=hours,
        false_alerts_per_normal_well_hour=false_openings / hours,
        missed_events=sum(r["first_alert_delay_s"] is None for r in timing),
        correctly_typed_events=sum(r["correctly_typed_opening"] for r in timing),
        event_records=len(timing), eligible_transitions=sum(r["transition_observed"] for r in timing),
        early_openings=sum((r["lead_to_established_s"] or 0) > 0 for r in timing),
        event_timing=timing,
    )
