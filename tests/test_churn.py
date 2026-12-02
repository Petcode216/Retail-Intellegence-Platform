"""
test_churn: shared metrics, the churn selection rule, split hygiene, shift diagnostic.

Where it sits:  `uv run pytest` -> THIS -> ml.evaluation.metrics, ml.churn.train
Inputs:         small synthetic arrays and frames
Outputs:        pass/fail
Concepts:       metric sanity checks (perfect / random / calibrated cases), deterministic
                selection rules, no evaluation rows in training, adversarial validation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ml import config
from ml.churn.train import adversarial_auc, make_logreg, select_model, split_frames
from ml.evaluation.metrics import (bootstrap_ci, classification_metrics,
                                   expected_calibration_error, regression_metrics,
                                   top_decile_capture)

# --- Metrics --------------------------------------------------------------------------------


def test_ece_is_zero_for_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p  # outcomes drawn at exactly the predicted rate
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.where(p > 0.5, 0.99, 0.01)) > 0.2


def test_classification_metrics_perfect_ranking():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0 and m["base_rate"] == 0.5


def test_top_decile_capture_perfect_vs_reversed():
    y = np.r_[np.zeros(90), np.full(10, 100.0)]  # 10 customers earn everything
    assert top_decile_capture(y, y) == 1.0
    assert top_decile_capture(y, -y) == 0.0


def test_regression_metrics_basic():
    m = regression_metrics([0, 10, 20], [0, 10, 20])
    assert m["mae"] == 0 and m["rmse"] == 0 and m["spearman"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 500), 0, 1)
    lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=200)
    assert lo <= roc_auc_score(y, p) <= hi and hi - lo < 0.2


# --- Selection rule -------------------------------------------------------------------------


def board(rows):
    return pd.DataFrame(rows, columns=["name", "family", "n_features", "active_roc_auc"])


def test_selection_ignores_baselines_and_prefers_simpler_on_ties():
    b = board([
        ("recency_only", "recency_logreg", 1, 0.99),  # baseline: never selectable
        ("lgbm_x", "lightgbm", 18, 0.7630),  # best by 0.0002 -> a tie
        ("logreg_all", "logreg", 26, 0.7615),
        ("logreg_small", "logreg", 18, 0.7628),
    ])
    assert select_model(b) == "logreg_small"  # simpler family, then fewer features


def test_selection_is_independent_of_row_order():
    b = board([("a", "logreg", 26, 0.760), ("b", "logreg", 18, 0.761), ("c", "lightgbm", 18, 0.80)])
    assert select_model(b) == select_model(b.iloc[::-1]) == "c"  # clear winner beyond tolerance


# --- Splits and shift -----------------------------------------------------------------------


def test_split_frames_never_trains_on_rows_whose_labels_reach_the_eval_cutoff():
    cutoffs = list(config.GRID_CUTOFFS)
    snaps = pd.DataFrame({"cutoff": cutoffs, "CustomerID": range(len(cutoffs))})
    train, evaluation = split_frames(snaps, config.VAL_CUTOFF)
    assert (train["cutoff"] + config.HORIZON <= config.VAL_CUTOFF).all()
    assert set(evaluation["cutoff"]) == {config.VAL_CUTOFF}


def test_adversarial_auc_detects_shift_and_not_noise():
    rng = np.random.default_rng(0)
    def frame(shift, ids):
        return pd.DataFrame({"a": rng.normal(shift, 1, 300), "b": rng.normal(0, 1, 300), "CustomerID": ids})
    same_auc, _ = adversarial_auc(frame(0, range(300)), frame(0, range(300, 600)), ["a", "b"])
    shifted_auc, top = adversarial_auc(frame(0, range(300)), frame(3, range(300, 600)), ["a", "b"])
    assert 0.35 < same_auc < 0.65
    assert shifted_auc > 0.95 and next(iter(top)) == "a"  # the shifted feature is named first


def test_logreg_pipeline_accepts_negative_trend_values():
    # spend_trend is a log difference (can be < 0): it must not go through log1p.
    df = pd.DataFrame({"recency_days": [1, 50, 100, 200], "spend_trend": [-3.0, -1.0, 0.5, 2.0]})
    model = make_logreg(["recency_days", "spend_trend"]).fit(df, [0, 0, 1, 1])
    assert np.isfinite(model.predict_proba(df)).all()
