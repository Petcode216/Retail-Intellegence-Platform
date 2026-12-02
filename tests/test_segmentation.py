"""
test_segmentation: the pieces of the segmentation step that encode decisions: k selection rule,
one-to-one naming, stability on clear clusters, churn separation metric.

Where it sits:  `uv run pytest` -> THIS -> ml.segmentation.train
Inputs:         synthetic profiles / blobs (fast, deterministic)
Outputs:        pass/fail
Concepts:       testing decision rules separately from data, assignment problem, ARI, ROC-AUC
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.segmentation.train import (CLUSTER_FEATURES, PROTOTYPES, bootstrap_stability,
                                   choose_k, churn_separation_auc, cluster_profiles,
                                   make_segmenter, name_clusters)


def k_table(rows):
    return pd.DataFrame(rows, columns=["k", "silhouette", "stability_ari"])


def test_choose_k_takes_best_silhouette_among_stable_actionable_k():
    table = k_table([(2, 0.31, 0.96), (3, 0.30, 0.95),  # best overall, but not actionable
                     (4, 0.25, 0.82), (5, 0.27, 0.70),  # 5 has better silhouette but unstable
                     (6, 0.23, 0.85)])
    assert choose_k(table) == 4


def test_choose_k_falls_back_to_most_stable_when_none_pass():
    table = k_table([(4, 0.25, 0.60), (5, 0.20, 0.75), (6, 0.30, 0.50)])
    assert choose_k(table) == 5


def test_names_match_nearest_prototype_one_to_one():
    names = ["Champions", "New Customers", "Lost Customers"]
    profiles = pd.DataFrame([PROTOTYPES[n] for n in names],
                            columns=["recentness", "frequency", "monetary", "tenure"], index=[7, 3, 5])
    mapping = name_clusters(profiles)
    assert mapping == {7: "Champions", 3: "New Customers", 5: "Lost Customers"}


def test_two_similar_clusters_never_share_a_name():
    champ = PROTOTYPES["Champions"]
    profiles = pd.DataFrame([champ, tuple(v * 0.9 for v in champ)],
                            columns=["recentness", "frequency", "monetary", "tenure"])
    mapping = name_clusters(profiles)
    assert len(set(mapping.values())) == 2


@pytest.fixture
def three_groups():
    """Three well-separated customer groups (in log space): whales, regulars, one-timers."""
    rng = np.random.default_rng(0)
    centers = {"whale": [5, 30, 20000, 800, 300, 360], "regular": [20, 6, 1500, 250, 60, 200],
               "one_time": [150, 1, 120, 120, 8, 150]}
    rows = []
    for c in centers.values():
        rows.append(np.exp(np.log1p(c) + rng.normal(0, 0.08, size=(60, len(c)))))
    return pd.DataFrame(np.vstack(rows), columns=CLUSTER_FEATURES)


def test_clear_clusters_are_stable_under_bootstrap(three_groups):
    assert bootstrap_stability(three_groups, k=3, n_boot=5) > 0.95


def test_recent_cluster_has_positive_recentness(three_groups):
    pipe = make_segmenter(3).fit(three_groups)
    prof = cluster_profiles(pipe, three_groups)
    whale_cluster = pipe.predict(three_groups.iloc[[0]])[0]  # first rows are whales (recency 5)
    assert prof.loc[whale_cluster, "recentness"] > 0


def test_churn_separation_auc_bounds():
    churn = pd.Series([0, 0, 1, 1])
    assert churn_separation_auc(churn, pd.Series(["a", "a", "b", "b"])) == 1.0  # perfect split
    assert churn_separation_auc(churn, pd.Series(["a", "b", "a", "b"])) == 0.5  # says nothing
