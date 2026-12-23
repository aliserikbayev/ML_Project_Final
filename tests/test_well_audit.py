"""Regression tests for the offline well ablation. No CatBoost installation required."""
import numpy as np
import pandas as pd
import pytest

from wellmonitor import well_audit as audit
from wellmonitor.features import FEATURES, LOCAL


def test_equal_mass_per_well_inside_each_class():
    weights = audit.well_weights([0, 0, 0, 0, 1, 1], ["a", "a", "a", "b", "a", "a"])
    assert weights.mean() == pytest.approx(1)
    assert weights[:3].sum() == pytest.approx(weights[3])
    assert weights[:4].sum() / weights[4:].sum() == pytest.approx(np.sqrt(2))


def test_no_mismatched_well_ids():
    with pytest.raises(ValueError):
        audit.well_weights([0, 1], ["a"])


def test_relative_view_uses_only_sensor_dynamics():
    assert set(audit.RELATIVE) <= set(FEATURES + LOCAL)
    assert not any(col.endswith((":coverage", ":mean")) for col in audit.RELATIVE)
    assert len(audit.RELATIVE) == len(set(audit.RELATIVE))


def test_training_rejects_other_splits_before_loading():
    for split in ("test", "validation"):
        with pytest.raises(ValueError, match="non-training"):
            audit.sampled_training([{"split": split}])


def test_sampling_keeps_wells_aligned_and_ignores_unknowns(monkeypatch):
    def fake_collect(rows, local):
        v = int(rows[0]["well"])
        return pd.DataFrame({"v": [v] * 2001}), np.r_[np.full(2000, v), np.nan], [], {}

    monkeypatch.setattr(audit, "collect", fake_collect)
    rows = [{"well": w, "split": "train"} for w in ("1", "2")]
    x, y, ids = audit.sampled_training(rows)
    np.testing.assert_array_equal(x.v, y)
    np.testing.assert_array_equal(np.array(ids, int), y)
    assert np.bincount(y).tolist() == [0, 1800, 1800]


def test_pr_envelope_filters_unknowns_and_preserves_ties():
    r = audit.pr_points(np.array([0, 1, np.nan, 2, 0]), [.8, .8, 1.0, .9, .2])
    assert r["prevalence"] == .5
    assert len(r["precision"]) == 101
    assert r["precision"][50] == 1
    assert r["precision"][-1] == pytest.approx(2/3, abs=1e-6)
    assert np.all(np.diff(r["precision"]) <= 0)


def test_pr_rejects_a_single_class():
    with pytest.raises(ValueError, match="normal and abnormal"):
        audit.pr_points(np.zeros(4), np.arange(4))
