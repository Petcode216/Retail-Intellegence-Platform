"""
test_system_eval: the pre-registered pass criteria and the per-user NDCG used for paired CIs.

Where it sits:  `uv run pytest` -> THIS -> ml.evaluation.system_eval
Inputs:         hand-built result dicts / recommendation lists
Outputs:        pass/fail
Concepts:       mechanical pass criteria (no judgment after seeing results), metric consistency
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.system_eval import criteria, per_user_ndcg, slice_columns
from ml.recommendation.train import ranking_metrics


def results(churn_lo=0.1, clv_lo=0.05, rec_lo=0.04, wape=0.18, naive=0.25, seg_auc=0.7):
    return {"churn": {"active_gain_ci95": [churn_lo, 0.2]}, "clv": {"spearman_gain_ci95": [clv_lo, 0.1]},
            "recs": {"new": {"ndcg_gain_ci95": [rec_lo, 0.06]}},
            "forecast": {"model": "m", "m": {"h30_wape": wape}, "seasonal_naive": {"h30_wape": naive}},
            "segments": {"churn_separation_auc": seg_auc}}


def test_all_criteria_pass_on_clear_gains():
    assert all(criteria(results()).values())


def test_a_ci_touching_zero_fails_its_criterion():
    c = criteria(results(churn_lo=-0.01, wape=0.30))
    assert not c["churn_active_auc_gain_ci_excludes_0"]
    assert not c["forecast_wape_below_seasonal_naive"]
    assert c["clv_spearman_gain_ci_excludes_0"]


def test_per_user_ndcg_mean_equals_ranking_metrics():
    recs = {1: ["a", "b", "c"], 2: ["x", "y", "z"], 3: ["q", "a", "w"]}
    truth = {1: {"b"}, 2: {"z", "x"}, 3: {"nope"}}
    assert per_user_ndcg(recs, truth, k=3).mean() == pytest.approx(ranking_metrics(recs, truth, k=3)["ndcg"])


def test_slice_labels():
    df = pd.DataFrame({"is_uk": [1, 0], "is_one_time_buyer": [1, 0], "first_seen_in_first_month": [0, 1],
                       "recency_days": [10, 200]})
    s = slice_columns(df, np.array(["Champions", "Lost Customers"]))
    assert s.loc[0, "market"] == "UK" and s.loc[1, "recency"] == "Dormant"
