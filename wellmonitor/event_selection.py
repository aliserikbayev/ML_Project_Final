"""Choose operating points from validation alerts, timing and classifications."""
import numpy as np

from .evaluation import MAX_NORMAL_ALARM, summarize


def objective(metrics):
    """Give each supported event type equal weight, even when one well dominates."""
    by_event = {}
    for row in metrics["event_timing"]:
        by_event.setdefault(row["event"], []).append(row)
    if not by_event:
        raise ValueError("Selection requires labeled validation events")

    detected, correct, early = [], [], []
    for rows in by_event.values():
        detected.append(np.mean([r["first_alert_delay_s"] is not None for r in rows]))
        correct.append(np.mean([r["correctly_typed_opening"] for r in rows]))
        transitions = [r for r in rows if r["transition_observed"]]
        if transitions:
            early.append(np.mean([(r["lead_to_established_s"] or 0) > 0 for r in transitions]))
    if not early:
        raise ValueError("Selection requires validation transitions")
    parts = dict(detection=float(np.mean(detected)), typing=float(np.mean(correct)),
                 early=float(np.mean(early)), macro_f1=metrics["macro_f1"])
    return dict(**parts, score=float(np.mean(list(parts.values()))))


def rank(metrics):
    return (objective(metrics)["score"], -metrics["false_alerts_per_normal_well_hour"],
            -metrics["normal_alarm_fraction"], metrics["threshold"])


def choose_threshold(records, y, scores, classes, false_rate_limit):
    """Keep one threshold for inference. Never search on the test recordings."""
    normal = scores[y == 0]
    if not len(normal):
        raise ValueError("No normal validation windows")
    grid = np.quantile(normal, [0.90, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999, 1])
    best, trace = None, []
    for t in np.unique(np.r_[grid, np.nextafter(grid, np.inf)]):
        if (normal >= t).mean() > MAX_NORMAL_ALARM:
            continue
        metrics = summarize(records, scores, classes, t)
        rate = metrics["false_alerts_per_normal_well_hour"]
        eligible = rate <= false_rate_limit
        trace.append(dict(threshold=float(t), eligible=eligible, false_per_hour=rate,
                          normal_alarm=metrics["normal_alarm_fraction"], **objective(metrics)))
        if eligible and (best is None or rank(metrics) > rank(best)):
            best = metrics
    if best is None:
        raise ValueError("No eligible validation threshold")
    return best, trace
