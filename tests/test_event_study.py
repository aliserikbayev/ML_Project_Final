"""Checks for event selection, immutable holdout membership and replay data."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from wellmonitor.data import manifest, validate_manifest
from wellmonitor.event_selection import choose_threshold, objective
from wellmonitor.event_study import nonoverlapping
from wellmonitor.replay import payloads


def test_additions_stay_in_the_original_well_groups():
    old = manifest()
    expanded = manifest(expanded=True)
    assert expanded[:len(old)] == old
    split = {row["well"]: row["split"] for row in old}
    extra = expanded[len(old):]
    assert all(split[r["well"]] == r["split"] for r in extra)
    assert Counter(r["split"] for r in extra) == {"train": 123, "validation": 39, "test": 63}
    assert len({r["git_blob"] for r in expanded}) == len(expanded)
    with pytest.raises(ValueError):
        validate_manifest([old[0], dict(old[1], git_blob=old[0]["git_blob"])])


def test_exclude_overlapping_recordings_by_well_and_time_bin(monkeypatch):
    def row(well, ts):
        return {"path": str(ts), "well": well, "ts": ts}
    monkeypatch.setattr("wellmonitor.event_study.read_record",
                        lambda r: pd.DataFrame(index=[r["ts"]]))
    fresh, excluded = nonoverlapping([row("A", 10)], [row("A", 19), row("B", 13),
                                                      row("B", 18), row("A", 20)])
    assert excluded == ["19", "18"]
    assert fresh == [row("B", 13), row("A", 20)]


def test_macro_event_weights_and_early_warning_eligibility():
    hit = dict(event=2, first_alert_delay_s=0, correctly_typed_opening=True,
               transition_observed=True, lead_to_established_s=30)
    miss = dict(event=4, first_alert_delay_s=None, correctly_typed_opening=False,
                transition_observed=False, lead_to_established_s=None)
    metrics = dict(macro_f1=0.4, event_timing=[hit, miss, miss, miss])
    result = objective(metrics)
    assert result == pytest.approx(dict(detection=.5, typing=.5, early=1., macro_f1=.4, score=.6))
    with pytest.raises(ValueError, match="transitions"):
        objective(dict(macro_f1=0.4, event_timing=[miss]))


def test_threshold_avoids_spurious_openings_and_detects_transition():
    raw = pd.Series([0] * 20 + [102, 102, 2, 2], index=np.arange(24) * 10)
    records = [({"event": "2", "path": "a"}, raw, raw.index)]
    y = raw.to_numpy() % 100
    scores = np.array([.1] * 18 + [.5, .1, .8, .8, .9, .9])
    val, trace = choose_threshold(records, y, scores, np.full(len(y), 2), 0)
    assert any(not row["eligible"] for row in trace)
    assert val["threshold"] > .5 and val["false_alerts"] == 0
    assert val["early_openings"] == val["correctly_typed_events"] == 1


def test_payload_drops_labels_and_respects_batch_order():
    frame = pd.DataFrame({"class": [0, 2], "P-TPT": [12., np.nan]}, index=[10, 20])
    batches = list(payloads("A", frame, 1))
    assert [i for i, _ in batches] == [0, 1]
    assert [p["readings"][0]["ts"] for _, p in batches] == [10, 20]
    assert batches[1][1]["readings"][0]["sensors"]["P-TPT"] is None
    assert "class" not in batches[0][1]["readings"][0]["sensors"]
