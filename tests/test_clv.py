"""
test_clv: the CLV building blocks: smearing correction, hurdle combination, rule baselines,
and the selection gate that blocks degenerate winners.

Where it sits:  `uv run pytest` -> THIS -> ml.clv.train
Inputs:         small synthetic arrays / frames
Outputs:        pass/fail
Concepts:       retransformation bias (Jensen), two-part models, metric gating
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.clv.train import hurdle_combine, predict_clv, select_model, smearing_factor


def test_smearing_is_one_without_error_and_corrects_lognormal_bias():
    assert smearing_factor(np.zeros(10)) == 1.0
    rng = np.random.default_rng(0)
    sigma = 0.8
    resid = rng.normal(0, sigma, 200_000)
    # For normal log-errors, E[exp(e)] = exp(sigma^2 / 2): the mean is above the median.
    assert smearing_factor(resid) == pytest.approx(np.exp(sigma ** 2 / 2), rel=0.02)


def test_hurdle_combine_is_probability_times_spend_and_never_negative():
    out = hurdle_combine(np.array([0.5, 1.2, -0.1]), np.array([100.0, 50.0, 80.0]))
    np.testing.assert_allclose(out, [50.0, 50.0, 0.0])  # p clipped to [0, 1]
    assert (hurdle_combine(np.array([0.9]), np.array([-5.0])) == 0).all()  # spend clipped at 0


def test_rule_baselines_use_the_right_columns():
    df = pd.DataFrame({"spend_90d": [10.0, 0.0], "spend_per_30d": [2.0, 5.0]})
    np.testing.assert_allclose(predict_clv(None, {"family": "trailing_90d"}, df), [10.0, 0.0])
    np.testing.assert_allclose(predict_clv(None, {"family": "rate_x3"}, df), [6.0, 15.0])
    np.testing.assert_allclose(predict_clv(None, {"family": "zero"}, df), [0.0, 0.0])


def test_selection_gate_blocks_models_that_rank_worse_than_trailing():
    board = pd.DataFrame([
        ("trailing_90d", 440.0, 0.46, 0.59),
        ("zero", 300.0, np.nan, 0.14),  # lowest MAE but ranks nobody -> gated out
        ("tweedie_a", 425.0, 0.53, 0.61),
        ("tweedie_b", 420.0, 0.45, 0.62),  # lower MAE but worse Spearman than trailing -> gated out
    ], columns=["name", "all_mae", "all_spearman", "all_top_decile_capture"])
    assert select_model(board) == "tweedie_a"
