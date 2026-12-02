"""
test_recommendation: matrix building, item similarity, discovery filtering, ranking metrics,
truth construction and bought-together lift, on toy data with hand-checkable answers.

Where it sits:  `uv run pytest` -> THIS -> ml.recommendation.train
Inputs:         tiny purchase tables
Outputs:        pass/fail
Concepts:       implicit feedback matrix, cosine similarity, precision/recall/NDCG, lift
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.recommendation.train import (bought_together, build_truth, fit_recommender,
                                     interaction_matrix, item_similarity, ranking_metrics,
                                     recommend)

T = pd.Timestamp("2011-06-13")


def hist_frame(rows):
    """rows: (customer, product, date)."""
    df = pd.DataFrame(rows, columns=["CustomerID", "StockCode", "InvoiceDate"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["InvoiceNo"] = df["CustomerID"].astype(str) + df["InvoiceDate"].dt.strftime("%Y%m%d")
    return df


@pytest.fixture
def toy():
    # A and B are always bought together; C is bought by others; customer 4 only has A.
    return hist_frame([
        (1, "A", "2011-05-01"), (1, "B", "2011-05-01"), (1, "A", "2011-05-20"),
        (2, "A", "2011-05-02"), (2, "B", "2011-05-02"),
        (3, "C", "2011-05-03"), (3, "D", "2011-05-03"),
        (4, "A", "2011-05-04"),
    ])


def test_interaction_matrix_counts_distinct_days(toy):
    X, users, items = interaction_matrix(toy, "log1p")
    assert X.shape == (4, 4)
    assert X[users.get_loc(1), list(items).index("A")] == pytest.approx(np.log1p(2))  # 2 days


def test_items_bought_together_are_each_others_nearest_neighbor(toy):
    X, _, items = interaction_matrix(toy, "binary")
    S = item_similarity(X, n_neighbors=1)
    a, b = list(items).index("A"), list(items).index("B")
    assert S[b].indices.tolist() == [a]  # B's only kept neighbor is A
    assert S[a, a] == 0  # never similar to itself


def test_item_cf_recommends_b_to_a_buyer_and_discovery_excludes_seen(toy):
    model = fit_recommender({"family": "item_cf", "weighting": "binary", "n_neighbors": 5}, toy, T)
    recs = recommend(model, [4], k=1, exclude_seen=True)
    assert recs[4] == ["B"]
    all_recs = recommend(model, [1], k=4, exclude_seen=True)
    assert not {"A", "B"} & set(all_recs[1])  # customer 1 already owns A and B


def test_unknown_customer_gets_popularity(toy):
    model = fit_recommender({"family": "popularity", "n_neighbors": 0}, toy, T)
    assert recommend(model, [999], k=1)[999] == ["A"]  # A has the most recent buyers


def test_ranking_metrics_hand_computed():
    recs = {1: ["x", "y", "z"], 2: ["q", "r", "s"]}
    truth = {1: {"y"}, 2: {"nothing"}}
    m = ranking_metrics(recs, truth, k=3)
    assert m["precision"] == pytest.approx((1 / 3 + 0) / 2)
    assert m["recall"] == pytest.approx((1 + 0) / 2)
    assert m["hit_rate"] == 0.5
    # customer 1: hit at rank 2 -> DCG = 1/log2(3); ideal = 1/log2(2) = 1
    assert m["ndcg"] == pytest.approx((1 / np.log2(3)) / 2)


def test_truth_new_items_exclude_products_bought_before(toy):
    future = hist_frame([(1, "A", "2011-06-20"), (1, "C", "2011-06-21"), (9, "C", "2011-06-22")])
    full = pd.concat([toy, future], ignore_index=True)
    truth_all, truth_new = build_truth(full, toy, T)
    assert truth_all[1] == {"A", "C"} and truth_new[1] == {"C"}
    assert 9 not in truth_all  # customer 9 has no history before T: not evaluated


def test_bought_together_lift():
    rows = [(f"I{i}", "A") for i in range(30)] + [(f"I{i}", "B") for i in range(30)]  # A+B together x30
    rows += [(f"J{i}", "C") for i in range(30)]  # C alone
    sales = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode"])
    pairs = bought_together(sales, min_count=20)
    ab = pairs[(pairs["StockCode"] == "A") & (pairs["other"] == "B")].iloc[0]
    # P(A and B) = 30/60, P(A) = P(B) = 30/60 -> lift = 0.5 / 0.25 = 2
    assert ab["lift"] == pytest.approx(2.0) and ab["confidence"] == pytest.approx(1.0)
    assert "C" not in set(pairs["other"])
