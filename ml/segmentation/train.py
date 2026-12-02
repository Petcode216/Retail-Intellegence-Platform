"""
segmentation.train: K-Means customer segments, chosen by quality + stability, named with the
UI's vocabulary, evaluated by how well they separate next-90-day churn and revenue.

Where it sits:  `python -m ml.segmentation.train` -> run()
                    -> data/features/snapshots.parquet (val + score snapshots)
                    -> search_k / choose_k -> fit_segmenter -> name_clusters -> evaluate
                    -> data/features/segments.parquet, reports/segmentation_metrics.json,
                       reports/figures/seg_*.png, MLflow experiment "segmentation"
Inputs:         snapshot rows (FEATURES from ml.features.snapshot)
Outputs:        segment id + name + 2-D coordinates per customer; metrics; fitted pipeline
Concepts:       K-Means, feature scaling (log + standardize), silhouette, Davies-Bouldin,
                bootstrap stability (adjusted Rand index), assignment problem (Hungarian
                algorithm) for naming, PCA projection, predictive validity of segments
"""

from __future__ import annotations

import json
import logging

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score, roc_auc_score,
                             silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml import config, viz
from ml.tracking import start_run

log = logging.getLogger(__name__)

# Behavior that defines a segment. All are heavy-tailed counts/amounts (EDA B), so they are
# log1p-transformed before standardizing; otherwise a few whales dominate every distance.
# tenure_days is included so "New Customers" can exist as a segment.
CLUSTER_FEATURES = ["recency_days", "n_purchase_days", "monetary", "aov", "distinct_products",
                    "tenure_days"]

K_RANGE = range(2, 11)  # searched (all reported)
ACTIONABLE_K = range(4, 9)  # chosen from: <4 cannot tell new / active / lapsing / lost apart,
#                             >8 is more segments than a marketing team can act on
MIN_STABILITY = 0.80  # bootstrap ARI below this = the clustering changes with the sample
N_BOOT = 20
SEED = 42

# Name prototypes in "profile space" (z-scores of the cluster centers):
#   (recentness = -recency, frequency, monetary, tenure). +1 = one std above the average customer.
# Each cluster gets the name whose prototype is nearest; each name used at most once.
PROTOTYPES = {
    "Champions": (1.0, 1.5, 1.5, 0.5),  # bought recently, often, a lot
    "Loyal Customers": (0.5, 1.0, 0.5, 1.0),  # steady, long-standing
    "Potential Loyalists": (0.5, 0.0, 0.0, -0.5),  # recent, average so far, fairly new
    "New Customers": (1.0, -1.0, -0.5, -1.5),  # just arrived: recent, few purchases, short tenure
    "At Risk": (-1.0, 0.5, 0.5, 0.5),  # used to be valuable, gone quiet
    "Lost Customers": (-1.5, -1.0, -1.0, 0.0),  # long silent, little history
}
PROFILE_AXES = ["recentness", "frequency", "monetary", "tenure"]


# ------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------


def make_segmenter(k: int, seed: int = SEED) -> Pipeline:
    """log1p -> standardize -> K-Means. One object, so the exact same transform is applied when
    scoring new customers (no train/serve skew)."""
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed)),
    ])


def _scaled(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """The space K-Means actually measures distances in (log + standardized)."""
    return pipe[:-1].transform(X)


def bootstrap_stability(X: pd.DataFrame, k: int, n_boot: int = N_BOOT, seed: int = SEED) -> float:
    """Mean adjusted Rand index between the full-data clustering and clusterings fitted on
    bootstrap resamples (all evaluated on the full data).

    ARI = 1: identical partitions; ~0: no better than random. If resampling the customers
    reshuffles who is in which segment, the segments are not a property of the data.
    """
    reference = make_segmenter(k, seed).fit(X).predict(X)
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        boot = make_segmenter(k, seed + b + 1).fit(X.iloc[idx])
        scores.append(adjusted_rand_score(reference, boot.predict(X)))
    return float(np.mean(scores))


def search_k(X: pd.DataFrame, k_range=K_RANGE, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Quality and stability for every k: the table behind the choice of k."""
    rows = []
    for k in k_range:
        pipe = make_segmenter(k).fit(X)
        Z, labels = _scaled(pipe, X), pipe.predict(X)
        rows.append({
            "k": k,
            "silhouette": silhouette_score(Z, labels),  # higher = tighter, better separated
            "davies_bouldin": davies_bouldin_score(Z, labels),  # lower = better
            "stability_ari": bootstrap_stability(X, k, n_boot),
            "inertia": pipe[-1].inertia_,
            "min_cluster_share": np.bincount(labels).min() / len(labels),
        })
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame, actionable=ACTIONABLE_K, min_stability=MIN_STABILITY) -> int:
    """Rule (D22): among actionable k with stability >= threshold, the best silhouette.
    Falls back to the most stable actionable k if none passes the threshold."""
    cand = table[table["k"].isin(list(actionable))]
    stable = cand[cand["stability_ari"] >= min_stability]
    pick = stable if len(stable) else cand.nlargest(1, "stability_ari")
    return int(pick.loc[pick["silhouette"].idxmax(), "k"])


# ------------------------------------------------------------------------------------------
# Naming and profiles
# ------------------------------------------------------------------------------------------


def cluster_profiles(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Mean position of each cluster on the 4 profile axes, in z-score units."""
    Z = pd.DataFrame(_scaled(pipe, X), columns=CLUSTER_FEATURES)
    Z["cluster"] = pipe.predict(X)
    m = Z.groupby("cluster").mean()
    return pd.DataFrame({
        "recentness": -m["recency_days"],  # low recency = recent = good
        "frequency": m["n_purchase_days"],
        "monetary": m["monetary"],
        "tenure": m["tenure_days"],
    })


def name_clusters(profiles: pd.DataFrame, prototypes: dict = PROTOTYPES) -> dict[int, str]:
    """Give each cluster a distinct name by solving an assignment problem.

    cost[i, j] = distance from cluster i's profile to name j's prototype. linear_sum_assignment
    (Hungarian algorithm) picks the one-to-one matching with the smallest total distance, so two
    clusters can never both become "Champions", and k < 6 simply leaves some names unused.
    """
    names = list(prototypes)
    P = np.array([prototypes[n] for n in names])
    C = profiles[PROFILE_AXES].to_numpy()
    cost = np.linalg.norm(C[:, None, :] - P[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return {int(profiles.index[r]): names[c] for r, c in zip(rows, cols)}


def segment_summary(df: pd.DataFrame, segment: pd.Series) -> pd.DataFrame:
    """Per-segment size and median behavior (+ next-90-day outcomes when labels exist)."""
    d = df.assign(segment=segment.values)
    g = d.groupby("segment")
    out = pd.DataFrame({
        "customers": g.size(),
        "share": g.size() / len(d),
        "median_recency_days": g["recency_days"].median(),
        "median_purchase_days": g["n_purchase_days"].median(),
        "median_monetary": g["monetary"].median(),
        "median_tenure_days": g["tenure_days"].median(),
    })
    if d["churn_90d"].notna().all():
        out["churn_rate_next90"] = g["churn_90d"].apply(lambda s: s.astype(float).mean())
        out["mean_revenue_next90"] = g["revenue_90d"].mean()
    return out.sort_values("median_monetary", ascending=False)


def churn_separation_auc(churn: pd.Series, segment: pd.Series) -> float:
    """How well segment membership ALONE ranks next-90-day churners (ROC-AUC).

    Score each customer by their segment's churn rate; 0.5 = segments say nothing about churn.
    In-sample on val by design: this measures separation, not a forecast (M5 does that).
    """
    y = churn.astype(float).to_numpy()
    seg_rate = pd.Series(y).groupby(segment.to_numpy()).transform("mean")
    return float(roc_auc_score(y, seg_rate))


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def plot_k_search(table: pd.DataFrame, k: int):
    import matplotlib.pyplot as plt
    viz.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, title in ((axes[0], "silhouette", "Silhouette (higher = better separated)"),
                           (axes[1], "stability_ari", "Bootstrap stability (ARI)")):
        ax.plot(table["k"], table[col], color=viz.BLUE, marker="o", markersize=5)
        pick = table.loc[table["k"] == k, col].iloc[0]
        ax.scatter([k], [pick], s=90, color=viz.BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"k = {k}", xy=(k, pick), xytext=(8, 8), textcoords="offset points", fontsize=9)
        ax.axvspan(min(ACTIONABLE_K) - 0.5, max(ACTIONABLE_K) + 0.5, color=viz.GRID, alpha=0.5, zorder=0)
        ax.set_title(title); ax.set_xlabel("k (shaded: actionable range)")
    axes[1].axhline(MIN_STABILITY, color=viz.INK_2, linewidth=1)
    return viz.save(fig, "seg_k_search")


def plot_segment_map(coords: np.ndarray, names: pd.Series, order: list[str]):
    """Small multiples: one panel per segment (blue) over all customers (grey). A single
    scatter with 4+ colors would fail the color-distinguishability rule."""
    import matplotlib.pyplot as plt
    viz.apply_style()
    n = len(order); cols = 3 if n > 4 else 2; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows), sharex=True, sharey=True)
    for ax, name in zip(np.ravel(axes), order):
        mask = (names == name).to_numpy()
        ax.scatter(coords[~mask, 0], coords[~mask, 1], s=4, color=viz.MUTED, alpha=0.5, linewidth=0)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=6, color=viz.BLUE, linewidth=0)
        ax.set_title(f"{name} ({mask.mean():.0%})", fontsize=10)
    for ax in np.ravel(axes)[n:]:
        ax.set_visible(False)
    fig.supxlabel("PC 1", color=viz.INK_2); fig.supylabel("PC 2", color=viz.INK_2)
    fig.tight_layout()
    return viz.save(fig, "seg_map")


def plot_outcomes(summary: pd.DataFrame):
    import matplotlib.pyplot as plt
    viz.apply_style()
    s = summary.sort_values("churn_rate_next90")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    a1.barh(s.index, s["churn_rate_next90"], color=viz.BLUE, height=0.65)
    a1.set_title("Next-90-day churn rate (val)"); a1.xaxis.set_major_formatter("{x:.0%}")
    a2.barh(s.index, s["mean_revenue_next90"], color=viz.BLUE, height=0.65)
    a2.set_title("Mean next-90-day revenue (£)")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return viz.save(fig, "seg_outcomes")


# ------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------


def run() -> dict:
    snaps = pd.read_parquet(config.SNAPSHOTS_PATH)
    val = snaps[snaps["split"] == "val"].reset_index(drop=True)
    score = snaps[snaps["split"] == "score"].reset_index(drop=True)
    Xv, Xs = val[CLUSTER_FEATURES].astype(float), score[CLUSTER_FEATURES].astype(float)

    # 1. Choose k on the val snapshot.
    table = search_k(Xv)
    k = choose_k(table)
    log.info("k search:\n%s\nchosen k = %d", table.round(3).to_string(index=False), k)

    # 2. Fit, name, evaluate on val.
    seg_val = make_segmenter(k).fit(Xv)
    names_val = name_clusters(cluster_profiles(seg_val, Xv))
    val_names = pd.Series(seg_val.predict(Xv)).map(names_val)
    summary_val = segment_summary(val, val_names)
    sep_auc = churn_separation_auc(val["churn_90d"], val_names)

    # 3. Production: refit on the scoring snapshot (today's customers, today's history length:
    #    features drift with history, D20), same k and naming rule. Diagnostic: does the val
    #    model, applied to the scoring snapshot, agree with the refit? (ARI)
    seg_prod = make_segmenter(k).fit(Xs)
    names_prod = name_clusters(cluster_profiles(seg_prod, Xs))
    prod_names = pd.Series(seg_prod.predict(Xs)).map(names_prod)
    transfer_ari = adjusted_rand_score(seg_val.predict(Xs), seg_prod.predict(Xs))
    summary_prod = segment_summary(score, prod_names)

    # 4. 2-D coordinates for the UI scatter (clusterX / clusterY): PCA of the scaled features.
    pca_val = PCA(n_components=2, random_state=SEED).fit(_scaled(seg_val, Xv))
    pca_prod = PCA(n_components=2, random_state=SEED).fit(_scaled(seg_prod, Xs))
    xy_val = pca_val.transform(_scaled(seg_val, Xv))
    xy_prod = pca_prod.transform(_scaled(seg_prod, Xs))

    out = pd.concat([
        val[["CustomerID", "cutoff", "split"]].assign(segment=val_names.values, pc1=xy_val[:, 0], pc2=xy_val[:, 1]),
        score[["CustomerID", "cutoff", "split"]].assign(segment=prod_names.values, pc1=xy_prod[:, 0], pc2=xy_prod[:, 1]),
    ], ignore_index=True)
    out.to_parquet(config.FEATURES_DIR / "segments.parquet", index=False)

    # 5. Figures + metrics file (the report cites these numbers, D17).
    order = list(summary_val.index)
    figs = [plot_k_search(table, k), plot_segment_map(xy_val, val_names, order), plot_outcomes(summary_val)]
    chosen = table.set_index("k").loc[k]
    metrics = {
        "k": k,
        "silhouette_val": round(float(chosen["silhouette"]), 3),
        "davies_bouldin_val": round(float(chosen["davies_bouldin"]), 3),
        "stability_ari_val": round(float(chosen["stability_ari"]), 3),
        "churn_separation_auc_val": round(sep_auc, 3),
        "transfer_ari_val_model_on_score": round(float(transfer_ari), 3),
        "pca_explained_variance_val": round(float(pca_val.explained_variance_ratio_.sum()), 3),
        "names_val": sorted(names_val.values()),
        "names_prod": sorted(names_prod.values()),
    }
    report = {
        "metrics": metrics,
        "k_search": table.round(4).to_dict(orient="records"),
        "segments_val": summary_val.round(3).reset_index().to_dict(orient="records"),
        "segments_prod": summary_prod.round(3).reset_index().to_dict(orient="records"),
    }
    (config.FEATURES_DIR.parent.parent / "reports").mkdir(exist_ok=True)
    report_path = viz.FIG_DIR.parent / "segmentation_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))

    # 6. Track the run.
    params = {"k": k, "features": CLUSTER_FEATURES, "k_range": list(K_RANGE),
              "actionable_k": list(ACTIONABLE_K), "min_stability": MIN_STABILITY,
              "n_boot": N_BOOT, "seed": SEED, "fit_snapshot_eval": str(config.VAL_CUTOFF.date()),
              "fit_snapshot_prod": str(config.SCORE_CUTOFF.date())}
    with start_run("segmentation", f"kmeans_k{k}", params=params, data_path=config.SNAPSHOTS_PATH):
        mlflow.log_metrics({m: v for m, v in metrics.items() if isinstance(v, float)})
        mlflow.log_dict(report, "segmentation_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
        mlflow.sklearn.log_model(seg_prod, name="segmenter_prod")
    log.info("metrics: %s", metrics)
    print(summary_val.round(3).to_string())
    print(summary_prod.round(3).to_string())
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
