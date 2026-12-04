"""
clv.train: predict each customer's revenue in the next 90 days (CLV_90d); compare naive
baselines, LightGBM with a Tweedie loss, and a hurdle model built on the M5 churn model.

Where it sits:  `python -m ml.clv.train` -> run()
                    -> data/features/snapshots.parquet (train cutoffs, val)
                    -> candidates -> select (MAE, gated by beating the trailing baseline on ranking)
                    -> reports/clv_metrics.json + reports/figures/clv_*.png + MLflow "clv"
                M9 reuses fit_clv / predict_clv / load_selected to refit and test.
Inputs:         snapshot rows: FEATURES + revenue_90d (+ churn_90d through the churn model)
Outputs:        selected CLV config + val metrics
Concepts:       zero-inflated heavy-tailed targets, Tweedie loss (compound Poisson-gamma),
                hurdle / two-part models, log-target retransformation bias and Duan's smearing,
                MAE vs ranking metrics, decile lift
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.model_selection import ParameterGrid

from ml import config, viz
from ml.churn import train as churn
from ml.evaluation.metrics import bootstrap_ci, regression_metrics
from ml.tracking import start_run

log = logging.getLogger(__name__)
SEED = 42
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "clv_metrics.json"
FEATURE_SETS = churn.FEATURE_SETS  # same "all" / "window_rate" sets as M5

TWEEDIE_GRID = list(ParameterGrid({
    "tweedie_variance_power": [1.2, 1.5],  # 1 = Poisson-like, 2 = gamma-like; zeros need < 2
    "num_leaves": [7, 15],
    "n_estimators": [300],
    "learning_rate": [0.03],
    "min_child_samples": [20],
}))
HURDLE_GRID = list(ParameterGrid({"num_leaves": [7, 15], "n_estimators": [300],
                                  "learning_rate": [0.03], "min_child_samples": [20]}))


def target(df: pd.DataFrame) -> np.ndarray:
    return df["revenue_90d"].astype(float).to_numpy()


def _lgbm_reg(**params) -> LGBMRegressor:
    return LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                         random_state=SEED, n_jobs=4, verbose=-1, **params)


# ------------------------------------------------------------------------------------------
# Hurdle model pieces
# ------------------------------------------------------------------------------------------


def smearing_factor(log_residuals: np.ndarray) -> float:
    """Duan's smearing estimate: E[exp(error)].

    A model fit on log1p(y) predicts the MEDIAN-ish of y after expm1, not the mean: averaging
    in log space then exponentiating underestimates (Jensen's inequality). Multiplying by the
    mean of exp(residuals) corrects the bias without assuming normal errors.
    """
    return float(np.mean(np.exp(log_residuals)))


def hurdle_combine(p_active: np.ndarray, spend_if_active: np.ndarray) -> np.ndarray:
    """E[revenue] = P(buys at all) * E[revenue | buys]: the two-part (hurdle) decomposition."""
    return np.clip(p_active, 0, 1) * np.clip(spend_if_active, 0, None)


# ------------------------------------------------------------------------------------------
# Fit / predict for every family (config dicts, so M9 can refit the selected one)
# ------------------------------------------------------------------------------------------


def fit_clv(cfg: dict, train: pd.DataFrame):
    family, feats = cfg["family"], cfg["features"]
    if family in ("zero", "trailing_90d", "rate_x3"):
        return None  # rule-based: nothing to fit
    X, y = train[feats].astype(float), target(train)
    if family == "tweedie":
        return _lgbm_reg(objective="tweedie", **cfg["params"]).fit(X, y)
    if family == "hurdle":
        # Part 1: P(active) = 1 - P(churn), from the M5-selected churn config fit on the SAME rows.
        ccfg = churn.load_selected()
        churn_model = churn.fit_model(ccfg, train)
        # Part 2: spend given a purchase, learned on buyers only, on the log scale.
        buyers = y > 0
        reg = _lgbm_reg(objective="regression", **cfg["params"]).fit(X[buyers], np.log1p(y[buyers]))
        resid = np.log1p(y[buyers]) - reg.predict(X[buyers])
        return {"churn_cfg": ccfg, "churn_model": churn_model, "reg": reg, "smear": smearing_factor(resid)}
    raise ValueError(f"unknown family {family}")


def predict_clv(model, cfg: dict, df: pd.DataFrame) -> np.ndarray:
    family = cfg["family"]
    if family == "zero":
        return np.zeros(len(df))
    if family == "trailing_90d":  # "next quarter looks like last quarter"
        return df["spend_90d"].astype(float).to_numpy()
    if family == "rate_x3":  # average monthly spend so far, times 3 months
        return 3 * df["spend_per_30d"].astype(float).to_numpy()
    X = df[cfg["features"]].astype(float)
    if family == "tweedie":
        return model.predict(X)
    if family == "hurdle":
        p_active = 1 - churn.predict_proba(model["churn_model"], model["churn_cfg"], df)
        spend = np.exp(model["reg"].predict(X)) * model["smear"] - 1  # inverse of log1p + smearing
        return hurdle_combine(p_active, spend)
    raise ValueError(f"unknown family {family}")


def candidate_configs() -> list[dict]:
    cands = [{"name": n, "family": n, "features": [], "params": {}} for n in ("zero", "trailing_90d", "rate_x3")]
    for fs, feats in FEATURE_SETS.items():
        for i, p in enumerate(TWEEDIE_GRID):
            cands.append({"name": f"tweedie_{fs}_{i}", "family": "tweedie", "features": feats, "params": p})
    for i, p in enumerate(HURDLE_GRID):
        cands.append({"name": f"hurdle_window_rate_{i}", "family": "hurdle",
                      "features": FEATURE_SETS["window_rate"], "params": p})
    return cands


def select_model(board: pd.DataFrame, baseline: str = "trailing_90d") -> str:
    """Rule (D24): lowest val MAE among models that ALSO beat the trailing baseline on Spearman
    and top-decile capture. The gate stops a degenerate winner: predicting 0 for everyone has a
    competitive MAE here (half the customers spend nothing) but ranks nobody."""
    b = board.set_index("name")
    gate = (b["all_spearman"].fillna(0) > b.loc[baseline, "all_spearman"]) & \
           (b["all_top_decile_capture"] > b.loc[baseline, "all_top_decile_capture"])
    passed = b[gate]
    pool = passed if len(passed) else b
    return str(pool["all_mae"].idxmin())


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def plot_leaderboard(board: pd.DataFrame, chosen: str):
    import matplotlib.pyplot as plt
    viz.apply_style()
    best = board.sort_values("all_mae").groupby("group").head(1).sort_values("all_mae", ascending=False)
    colors = [viz.BLUE if n == chosen else viz.MUTED for n in best["name"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, col, title, fmt in ((axes[0], "all_mae", "Val MAE (£, lower = better)", "£{:,.0f}"),
                                (axes[1], "all_top_decile_capture", "Top-10% revenue capture", "{:.0%}")):
        ax.barh(best["group"], best[col], color=colors, height=0.65)
        for y, v in enumerate(best[col]):
            ax.annotate(fmt.format(v), xy=(v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_title(title); ax.grid(axis="y", visible=False)
    axes[1].xaxis.set_major_formatter("{x:.0%}")
    fig.tight_layout()
    return viz.save(fig, "clv_leaderboard")


def plot_deciles(y: np.ndarray, pred: np.ndarray):
    """Decile lift: customers ranked by predicted CLV into 10 equal groups; actual vs predicted
    mean revenue per group (same unit, one axis)."""
    import matplotlib.pyplot as plt
    viz.apply_style()
    order = np.argsort(-pred, kind="stable")
    groups = np.array_split(order, 10)
    actual = [y[g].mean() for g in groups]; predicted = [pred[g].mean() for g in groups]
    x = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x, actual, color=viz.BLUE, width=0.65, label="Actual mean revenue")
    ax.plot(x, predicted, color=viz.ORANGE, marker="o", markersize=5, label="Predicted mean")
    ax.set_xticks(x, [f"D{i}" for i in x]); ax.set_xlabel("Predicted CLV decile (D1 = highest)")
    ax.set_ylabel("£ in next 90 days"); ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    ax.set_title("Selected CLV model: decile lift on val")
    return viz.save(fig, "clv_deciles")


# ------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------


def load_selected() -> dict:
    return json.loads(REPORT_PATH.read_text())["selected"]


def run() -> dict:
    snaps = pd.read_parquet(config.SNAPSHOTS_PATH)
    train, val = churn.split_frames(snaps, config.VAL_CUTOFF)
    y_val, act = target(val), churn.active_mask(val)

    rows, preds = [], {}
    for cfg in candidate_configs():
        pred = predict_clv(fit_clv(cfg, train), cfg, val)
        m_all, m_act = regression_metrics(y_val, pred), regression_metrics(y_val[act], pred[act])
        group = cfg["family"] if cfg["family"] in ("zero", "trailing_90d", "rate_x3", "hurdle") \
            else f"tweedie_{'all' if 'tweedie_all' in cfg['name'] else 'window_rate'}"
        rows.append({"name": cfg["name"], "group": group, "family": cfg["family"],
                     **{f"all_{k}": v for k, v in m_all.items()}, **{f"active_{k}": v for k, v in m_act.items()}})
        preds[cfg["name"]] = pred
        with start_run("clv", cfg["name"], params={"family": cfg["family"], "n_features": len(cfg["features"]), **cfg["params"]},
                       data_path=config.SNAPSHOTS_PATH, tags={"stage": "select", "eval_cutoff": str(config.VAL_CUTOFF.date())}):
            mlflow.log_metrics({f"val_all_{k}": v for k, v in m_all.items() if np.isfinite(v)} |
                               {f"val_active_{k}": v for k, v in m_act.items() if np.isfinite(v)})
    board = pd.DataFrame(rows)
    chosen = select_model(board)
    cfg = next(c for c in candidate_configs() if c["name"] == chosen)
    p_best, p_base = preds[chosen], preds["trailing_90d"]
    log.info("selected %s", chosen)

    mae = lambda yy, pp: float(np.abs(pp - yy).mean())
    detail = {
        "selected_all": regression_metrics(y_val, p_best) | {"mae_ci95": bootstrap_ci(mae, y_val, p_best, n_boot=500)},
        "trailing_all": regression_metrics(y_val, p_base) | {"mae_ci95": bootstrap_ci(mae, y_val, p_base, n_boot=500)},
        "mae_gain_vs_trailing_ci95": bootstrap_ci(lambda yy, a, b: mae(yy, b) - mae(yy, a), y_val, p_best, p_base, n_boot=500),
        # Ranking gain (paired: same resampled customers for both models).
        "spearman_gain_vs_trailing_ci95": bootstrap_ci(
            lambda yy, a, b: spearmanr(yy, a).statistic - spearmanr(yy, b).statistic, y_val, p_best, p_base, n_boot=500),
        "val_mean_revenue": float(y_val.mean()), "val_zero_share": float((y_val == 0).mean()),
    }
    figs = [plot_leaderboard(board, chosen), plot_deciles(y_val, p_best)]
    report = {
        "train_cutoffs": [str(t.date()) for t in churn.training_cutoffs(config.VAL_CUTOFF)],
        "n_train": len(train), "n_val": len(val),
        "selected": {k: cfg[k] for k in ("name", "family", "features", "params")},
        "val_detail": detail,
        "leaderboard": board.round(4).sort_values("all_mae").to_dict(orient="records"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float))
    with start_run("clv", f"selected_{chosen}", params={"selected": chosen}, data_path=config.SNAPSHOTS_PATH,
                   tags={"stage": "selected"}):
        mlflow.log_dict(report, "clv_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
    show = ["name", "all_mae", "all_rmse", "all_spearman", "all_top_decile_capture", "all_total_pred_vs_actual", "active_mae"]
    print(board.sort_values("all_mae")[show].round(3).to_string(index=False))
    print(json.dumps(detail, indent=1, default=float))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
