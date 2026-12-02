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


def test_risk_factors_group_correlated_features_and_center_on_population():
    # Two collinear recency features with opposite-sign contributions cancel inside "Recency".
    contrib = pd.DataFrame({"recency_days": [-0.5, 0.5, 0.0], "recency_ratio": [0.9, -0.3, 0.0],
                            "n_invoices_90d": [0.0, 0.0, 0.0]})
    raw = pd.DataFrame({"recency_days": [100, 5, 30], "recency_ratio": [3.0, 0.2, 1.0], "n_invoices_90d": [0, 3, 1]})
    out = top_risk_factors(contrib, raw, pd.Series([1, 2, 3]), min_weight=0.01)
    # centered group sums: customer 1: (0.4 - 0.2) = 0.2 > 0 -> listed; customer 2: (0.2 - 0.2) = 0 -> not
    assert out["CustomerID"].tolist() == [1]
    assert out.loc[0, "factor"] == "Recency" and out.loc[0, "weight"] == pytest.approx(0.2)
    assert "100 days since last purchase" in out.loc[0, "note"]
