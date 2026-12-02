"""
churn.train: predict P(no purchase in the next 90 days) per customer; compare baselines,
logistic regression and LightGBM on the val snapshot; measure train->val shift first.

Where it sits:  `python -m ml.churn.train` -> run()
                    -> data/features/snapshots.parquet
                    -> adversarial_auc (shift) -> candidates (fit on training_cutoffs(VAL), score val)
                    -> select (val ROC-AUC on recently active customers)
                    -> reports/churn_metrics.json + reports/figures/churn_*.png + MLflow "churn"
                M6 (hurdle CLV) and M9 (refit + test) reuse fit_model / predict_proba / load_selected.
Inputs:         snapshot rows: FEATURES + churn_90d
Outputs:        selected model config (family, feature set, params) + val metrics
Concepts:       baselines, logistic regression vs gradient-boosted trees, adversarial validation,
                group k-fold, ranking vs calibration metrics, slice evaluation, selection on a
                held-out snapshot (no CV across overlapping snapshots)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml import config, viz
from ml.evaluation.metrics import bootstrap_ci, classification_metrics, reliability_table
from ml.features.snapshot import FEATURES, training_cutoffs
from ml.tracking import start_run

log = logging.getLogger(__name__)
SEED = 42
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "churn_metrics.json"

# Features whose values grow with history length (D20): they drift between snapshots.
CUMULATIVE = ["tenure_days", "first_seen_in_first_month", "n_purchase_days", "n_invoices",
              "monetary", "log_monetary", "distinct_products", "n_gaps"]
FEATURE_SETS = {
    "all": FEATURES,
    "window_rate": [f for f in FEATURES if f not in CUMULATIVE],  # comparable across cutoffs
}
# Non-negative, right-skewed columns get log1p before scaling in the linear model.
# (spend_trend can be negative and is already a log difference: passed through.)
SKEWED = ["recency_days", "tenure_days", "n_purchase_days", "n_invoices", "n_invoices_90d",
          "purchase_days_per_30d", "monetary", "spend_90d", "spend_prev_90d", "spend_per_30d",
          "aov", "avg_lines_per_invoice", "distinct_products", "median_unit_price", "n_gaps",
          "gap_mean", "gap_median", "gap_std", "recency_ratio"]

LGBM_GRID = list(ParameterGrid({
    "n_estimators": [200, 400],
    "learning_rate": [0.03],
    "num_leaves": [7, 15, 31],
    "min_child_samples": [20, 50],
}))


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------


def split_frames(snaps: pd.DataFrame, eval_cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows = snapshots whose labels are complete by eval_cutoff; eval rows = that snapshot."""
    train = snaps[snaps["cutoff"].isin(training_cutoffs(eval_cutoff))].reset_index(drop=True)
    evaluation = snaps[snaps["cutoff"] == eval_cutoff].reset_index(drop=True)
    return train, evaluation


def target(df: pd.DataFrame) -> np.ndarray:
    return df["churn_90d"].astype(float).to_numpy()


def active_mask(df: pd.DataFrame) -> np.ndarray:
    """Recently active slice: bought within the last 90 days. Long-dormant customers are easy
    'churned' calls; this slice is where a retention model has to earn its keep."""
    return (df["recency_days"] <= config.HORIZON_DAYS).to_numpy()


# ------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------


def make_logreg(features: list[str]) -> Pipeline:
    skewed = [f for f in features if f in SKEWED]
    rest = [f for f in features if f not in SKEWED]
    prep = ColumnTransformer([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), skewed),
        ("pass", "passthrough", rest),
    ])
    return Pipeline([("prep", prep), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, max_iter=2000))])


def make_lgbm(params: dict) -> LGBMClassifier:
    # subsample/colsample add randomness that reduces overfitting on ~4.4k rows; n_jobs=4 keeps
    # the laptop responsive; verbose=-1 silences per-iteration logs.
    return LGBMClassifier(objective="binary", subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          reg_lambda=1.0, random_state=SEED, n_jobs=4, verbose=-1, **params)


def fit_model(cfg: dict, train: pd.DataFrame):
    """Fit a model described by a config dict {family, features, params} (used again in M6/M9)."""
    X, y = train[cfg["features"]].astype(float), target(train)
    if cfg["family"] == "majority":
        return float(y.mean())
    if cfg["family"] in ("logreg", "recency_logreg"):
        return make_logreg(cfg["features"]).fit(X, y)
    if cfg["family"] == "lightgbm":
        return make_lgbm(cfg["params"]).fit(X, y)
    raise ValueError(f"unknown family {cfg['family']}")


def predict_proba(model, cfg: dict, df: pd.DataFrame) -> np.ndarray:
    if cfg["family"] == "majority":
        return np.full(len(df), model)
    return model.predict_proba(df[cfg["features"]].astype(float))[:, 1]


def candidate_configs() -> list[dict]:
    cands = [
        {"name": "majority", "family": "majority", "features": ["recency_days"], "params": {}},
        {"name": "recency_only", "family": "recency_logreg", "features": ["recency_days"], "params": {}},
    ]
    for fs, feats in FEATURE_SETS.items():
        cands.append({"name": f"logreg_{fs}", "family": "logreg", "features": feats, "params": {}})
        for i, params in enumerate(LGBM_GRID):
            cands.append({"name": f"lgbm_{fs}_{i:02d}", "family": "lightgbm", "features": feats,
                          "params": params, "feature_set": fs})
    return cands


# ------------------------------------------------------------------------------------------
# Shift diagnostic
# ------------------------------------------------------------------------------------------


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame, features: list[str], seed: int = SEED):
    """Adversarial validation: can a classifier tell rows of `a` from rows of `b`?

    AUC ~0.5 -> same distribution; AUC near 1 -> strong covariate shift. Out-of-fold predictions
    with folds GROUPED by CustomerID (the same customer sits in both sets), so the classifier
    cannot just memorize customers. Returns (auc, top shifted features by gain).
    """
    X = pd.concat([a[features], b[features]], ignore_index=True).astype(float)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    groups = pd.concat([a["CustomerID"], b["CustomerID"]], ignore_index=True).to_numpy()
    oof = np.zeros(len(X))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    clf_params = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20}
    for tr, te in cv.split(X, y, groups):
        oof[te] = make_lgbm(clf_params).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    full = make_lgbm(clf_params).fit(X, y)
    gain = pd.Series(full.booster_.feature_importance("gain"), index=features)
    return float(roc_auc_score(y, oof)), (gain / gain.sum()).nlargest(5).round(3).to_dict()


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def plot_leaderboard(board: pd.DataFrame, chosen: str):
    import matplotlib.pyplot as plt
    viz.apply_style()
    # One row per family/feature set: baselines, logreg, best LightGBM per feature set.
    rows = board.sort_values("active_roc_auc", ascending=False).groupby("group").head(1)
    rows = rows.sort_values("active_roc_auc")
    colors = [viz.BLUE if n == chosen else viz.MUTED for n in rows["name"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, col, title in ((axes[0], "all_roc_auc", "Val ROC-AUC: all customers"),
                           (axes[1], "active_roc_auc", "Val ROC-AUC: active ≤ 90 d")):
        ax.barh(rows["group"], rows[col], color=colors, height=0.65)
        for y, v in enumerate(rows[col]):
            ax.annotate(f"{v:.3f}", xy=(v, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9)
        ax.set_xlim(0.45, 1.0); ax.set_title(title); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return viz.save(fig, "churn_leaderboard")


def plot_reliability(table: pd.DataFrame):
    import matplotlib.pyplot as plt
    viz.apply_style()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.AXIS, linewidth=1)
    ax.plot(table["mean_pred"], table["observed"], color=viz.BLUE, marker="o", markersize=5)
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration on val (selected model)")
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.yaxis.set_major_formatter("{x:.0%}")
    return viz.save(fig, "churn_reliability")


def plot_importance(model, features: list[str]):
    import matplotlib.pyplot as plt
    viz.apply_style()
    gain = pd.Series(model.booster_.feature_importance("gain"), index=features)
    top = (gain / gain.sum()).nlargest(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color=viz.BLUE, height=0.65)
    ax.set_title("What drives the churn model (share of total gain)")
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.grid(axis="y", visible=False)
    return viz.save(fig, "churn_importance")


def plot_coefficients(pipe: Pipeline):
    """Standardized logistic-regression coefficients: + raises churn odds, - lowers them.
    Inputs are scaled to unit variance, so sizes are comparable (per 1 std of the feature)."""
    import matplotlib.pyplot as plt
    viz.apply_style()
    names = [n.split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
    coef = pd.Series(pipe[-1].coef_[0], index=names)
    top = coef.reindex(coef.abs().sort_values(ascending=False).index[:12])[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    # Polarity -> diverging pair: red raises churn odds, blue lowers them.
    ax.barh(top.index, top.values, color=[viz.RED if v > 0 else viz.BLUE for v in top.values], height=0.65)
    ax.axvline(0, color=viz.AXIS, linewidth=1)
    ax.set_title("Churn drivers (log-odds per 1 std; red raises, blue lowers)")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, "churn_coefficients")


# ------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------


COMPLEXITY = {"logreg": 0, "lightgbm": 1}  # lower = simpler, preferred on ties


def select_model(board: pd.DataFrame, tol: float = 0.002) -> str:
    """Selection rule (D23): best val ROC-AUC on the recently active slice among real models
    (baselines excluded). Candidates within `tol` of the best count as tied; ties go to the
    simpler model: simpler family, then fewer features, then higher AUC, then name.
    Deterministic: the result never depends on row order."""
    models = board[board["family"].isin(list(COMPLEXITY))].copy()
    near = models[models["active_roc_auc"] >= models["active_roc_auc"].max() - tol].copy()
    near["complexity"] = near["family"].map(COMPLEXITY)
    near = near.sort_values(["complexity", "n_features", "active_roc_auc", "name"],
                            ascending=[True, True, False, True])
    return str(near.iloc[0]["name"])


def load_selected() -> dict:
    """The selected config written by run(); M6 and M9 refit it on their own training cutoffs."""
    return json.loads(REPORT_PATH.read_text())["selected"]


def run() -> dict:
    snaps = pd.read_parquet(config.SNAPSHOTS_PATH)
    train, val = split_frames(snaps, config.VAL_CUTOFF)
    y_val, act = target(val), active_mask(val)
    log.info("train rows %d (cutoffs %s), val rows %d", len(train),
             [str(t.date()) for t in training_cutoffs(config.VAL_CUTOFF)], len(val))

    shift = {fs: dict(zip(("auc", "top_features"), adversarial_auc(train, val, feats)))
             for fs, feats in FEATURE_SETS.items()}
    log.info("adversarial validation (train vs val): %s", {k: round(v["auc"], 3) for k, v in shift.items()})

    rows, preds = [], {}
    for cfg in candidate_configs():
        model = fit_model(cfg, train)
        p = predict_proba(model, cfg, val)
        m_all, m_act = classification_metrics(y_val, p), classification_metrics(y_val[act], p[act])
        group = cfg["name"] if cfg["family"] != "lightgbm" else f"lgbm_{cfg['feature_set']}"
        rows.append({"name": cfg["name"], "group": group, "family": cfg["family"],
                     "n_features": len(cfg["features"]),
                     **{f"all_{k}": v for k, v in m_all.items()},
                     **{f"active_{k}": v for k, v in m_act.items()}})
        preds[cfg["name"]] = p
        with start_run("churn", cfg["name"], params={"family": cfg["family"], "n_features": len(cfg["features"]),
                                                    **cfg["params"]}, data_path=config.SNAPSHOTS_PATH,
                       tags={"stage": "select", "eval_cutoff": str(config.VAL_CUTOFF.date())}):
            mlflow.log_metrics({f"val_all_{k}": v for k, v in m_all.items()} |
                               {f"val_active_{k}": v for k, v in m_act.items()})
    board = pd.DataFrame(rows)

    # Selection rule (D23): best val ROC-AUC on the recently active slice among real models;
    # ties (within 0.002) go to the simpler model (logreg before LightGBM, fewer leaves/trees).
    chosen_name = select_model(board)
    chosen_cfg = next(c for c in candidate_configs() if c["name"] == chosen_name)
    log.info("selected %s", chosen_name)

    # Evaluate the chosen model on val with bootstrap CIs, next to the recency baseline.
    p_best, p_rec = preds[chosen_name], preds["recency_only"]
    ci = lambda yy, pp: bootstrap_ci(roc_auc_score, yy, pp, n_boot=500)
    detail = {
        "selected_all": classification_metrics(y_val, p_best) | {"roc_auc_ci95": ci(y_val, p_best)},
        "selected_active": classification_metrics(y_val[act], p_best[act]) | {"roc_auc_ci95": ci(y_val[act], p_best[act])},
        "recency_all": classification_metrics(y_val, p_rec) | {"roc_auc_ci95": ci(y_val, p_rec)},
        "recency_active": classification_metrics(y_val[act], p_rec[act]) | {"roc_auc_ci95": ci(y_val[act], p_rec[act])},
        # Paired bootstrap of the AUC gain over the baseline (same resampled customers for both).
        "gain_vs_recency_active_ci95": bootstrap_ci(
            lambda yy, a, b: roc_auc_score(yy, a) - roc_auc_score(yy, b), y_val[act], p_best[act], p_rec[act], n_boot=500),
    }
    reliab = reliability_table(y_val, p_best)

    figs = [plot_leaderboard(board, chosen_name), plot_reliability(reliab)]
    final_model = fit_model(chosen_cfg, train)
    if chosen_cfg["family"] == "lightgbm":
        figs.append(plot_importance(final_model, chosen_cfg["features"]))
    elif chosen_cfg["family"] == "logreg":
        figs.append(plot_coefficients(final_model))

    report = {
        "train_cutoffs": [str(t.date()) for t in training_cutoffs(config.VAL_CUTOFF)],
        "n_train": len(train), "n_val": len(val), "val_active_share": float(act.mean()),
        "shift_adversarial_auc": shift,
        "selected": {k: chosen_cfg[k] for k in ("name", "family", "features", "params")},
        "val_detail": detail,
        "reliability_val": reliab.round(4).to_dict(orient="records"),
        "leaderboard": board.round(4).sort_values("active_roc_auc", ascending=False).to_dict(orient="records"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float))
    with start_run("churn", f"selected_{chosen_name}", params={"selected": chosen_name},
                   data_path=config.SNAPSHOTS_PATH, tags={"stage": "selected"}):
        mlflow.log_dict(report, "churn_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
    show = ["name", "all_roc_auc", "all_pr_auc", "all_brier", "active_roc_auc", "active_brier"]
    print(board.sort_values("active_roc_auc", ascending=False)[show].head(12).round(4).to_string(index=False))
    print(board[board["family"].isin(["majority", "recency_logreg", "logreg"])][show].round(4).to_string(index=False))
    print(json.dumps({"shift": {k: v["auc"] for k, v in shift.items()}, "detail": detail}, indent=1, default=float))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
