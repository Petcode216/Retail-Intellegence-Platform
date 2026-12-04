"""
test_scoring: the batch job's pure helpers: fixed risk bands, KPI windows, drift reference
histograms, grouped + centered risk factors.

Where it sits:  `uv run pytest` -> THIS -> ml.scoring.batch
Inputs:         toy arrays / frames
Outputs:        pass/fail
Concepts:       fixed thresholds (D27), reference distributions for PSI, attribution grouping
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.scoring.batch import histogram_reference, kpis, risk_level, top_risk_factors


def test_risk_levels_are_probability_thirds():
    assert risk_level(np.array([0.0, 0.33, 0.34, 0.66, 0.67, 1.0])).tolist() == \
        ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_kpi_change_compares_last_30_days_with_the_30_before():
    end = pd.Timestamp("2011-12-09")
    sales = pd.DataFrame({
        "InvoiceDate": [end - pd.Timedelta(days=45), end - pd.Timedelta(days=5)],
        "InvoiceNo": ["a", "b"], "CustomerID": [1, 2], "TotalPrice": [100.0, 150.0]})
    k = kpis(sales, end=end)
    assert k["revenueChangePct"] == pytest.approx(50.0)
    assert k["totalRevenue"] == 250.0 and k["totalOrders"] == 2


def test_histogram_reference_proportions_sum_to_one_and_handle_binary():
    ref = histogram_reference(pd.Series(np.arange(100.0)))
    assert sum(ref["proportions"]) == pytest.approx(1.0) and len(ref["proportions"]) == 10
    binary = histogram_reference(pd.Series([0, 0, 0, 1]))
    assert sum(binary["proportions"]) == pytest.approx(1.0)


# Raw values the notes read (one row per toy customer); shared by the two factor tests below.
RAW3 = pd.DataFrame({"recency_days": [100, 5, 30], "recency_ratio": [3.0, 0.2, 1.0], "gap_median": [33, 25, 30],
                     "is_one_time_buyer": [0, 0, 0], "n_invoices_90d": [0, 3, 1]})


def test_risk_factors_group_correlated_features_and_center_on_population():
    # Two collinear recency features with opposite-sign contributions cancel inside the group.
    contrib = pd.DataFrame({"recency_days": [-0.5, 0.5, 0.0], "recency_ratio": [0.9, -0.3, 0.0],
                            "n_invoices_90d": [0.0, 0.0, 0.0]})
    out = top_risk_factors(contrib, RAW3, pd.Series([1, 2, 3]), min_weight=0.01)
    # centered group sums: customer 1: (0.4 - 0.2) = 0.2 > 0 -> listed; customer 2: (0.2 - 0.2) = 0 -> not
    assert out["CustomerID"].tolist() == [1]
    assert out.loc[0, "factor"] == "Recency & rhythm" and out.loc[0, "weight"] == pytest.approx(0.2)
    assert out.loc[0, "note"] == "Last order 100 days ago; usually orders every ~33 days"


def test_recent_frequent_buyer_is_not_blamed_on_recency():
    """Regression (D33): recency_ratio = recency_days / gap_median, so its gap half must cancel
    against the gap features in the SAME group. Numbers are customer 14646's real centered
    contributions (ordered 2 days ago, churn 0.4%): recency_days +0.71, recency_ratio -0.45,
    gap_median -0.51. Grouped apart (D28), recency alone summed to +0.26 and was listed as
    raising risk; merged, the group sums to -0.25 and correctly does not appear."""
    contrib = pd.DataFrame({"recency_days": [0.71, -0.71, 0.0], "recency_ratio": [-0.45, 0.45, 0.0],
                            "gap_median": [-0.51, 0.51, 0.0]})  # column means are 0: already centered
    out = top_risk_factors(contrib, RAW3, pd.Series([1, 2, 3]))
    assert 1 not in out["CustomerID"].tolist()  # recent, frequent buyer: nothing risk-raising
    # The mirror customer (overdue, slow) still gets the merged factor, at +0.25.
    assert out.query("CustomerID == 2")["factor"].tolist() == ["Recency & rhythm"]
