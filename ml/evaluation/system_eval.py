"""
evaluation.system_eval: the ONE final test-set evaluation of every model, run exactly as
pre-registered in D27 (refits, baselines, metrics, slices, pass criteria).

Where it sits:  `python -m ml.evaluation.system_eval` -> run()
                    -> churn / clv: refit selected configs on training_cutoffs(TEST), score the
                       test snapshot (2011-09-11), compare with baselines refit the same way
                    -> recommendation: fit before 2011-09-11, truth = next 90 days
                    -> forecasting: holdout origin 2011-11-09, 30 days
                    -> segments: K-Means (k=4) fit on the test snapshot's own features
                    -> reports/system_eval_metrics.json + reports/figures/se_*.png + MLflow "system_eval"
Inputs:         snapshots.parquet, processed tables, the selected configs from M5-M8
Outputs:        test metrics with 95% bootstrap CIs, slice tables, pass/fail per criterion
Concepts:       held-out test set used once, pre-registration, paired bootstrap for gains,
                slice-based error analysis, calibration under prior shift, interval coverage
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ml import config, viz
from ml.churn import train as churn
from ml.clv import train as clv
from ml.evaluation.metrics import (bootstrap_ci, classification_metrics, regression_metrics,
                                   reliability_table)
from ml.features.snapshot import history_at
from ml.forecasting import train as fc
from ml.recommendation import train as rec
from ml.segmentation import train as seg
from ml.tracking import start_run

log = logging.getLogger(__name__)
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "system_eval_metrics.json"
N_BOOT = 1000
RECENCY_BASELINE = {"name": "recency_only", "family": "recency_logreg", "features": ["recency_days"], "params": {}}
TRAILING_BASELINE = {"name": "trailing_90d", "family": "trailing_90d", "features": [], "params": {}}


def _ci(fn, *arrays):
    return list(bootstrap_ci(fn, *arrays, n_boot=N_BOOT))


def slice_columns(df: pd.DataFrame, segments: np.ndarray) -> pd.DataFrame:
    """The D27 slices as readable labels."""
    return pd.DataFrame({
        "market": np.where(df["is_uk"] == 1, "UK", "Export"),
        "buyer_type": np.where(df["is_one_time_buyer"] == 1, "One-time", "Repeat"),
        "tenure": np.where(df["first_seen_in_first_month"] == 1, "First seen Dec 2010", "Later"),
        "recency": np.where(df["recency_days"] <= config.HORIZON_DAYS, "Active ≤ 90 d", "Dormant"),
        "segment": segments,
    })


def test_segments(test: pd.DataFrame) -> np.ndarray:
    """Segments for the test snapshot from a K-Means fit on the test snapshot's own features
    (k = 4 and naming rule from M4; labels never used). See D27 for why not the prod model."""
    X = test[seg.CLUSTER_FEATURES].astype(float)
    model = seg.make_segmenter(4).fit(X)
    names = seg.name_clusters(seg.cluster_profiles(model, X))
    return pd.Series(model.predict(X)).map(names).to_numpy()


# ------------------------------------------------------------------------------------------
# Per model
# ------------------------------------------------------------------------------------------


def eval_churn(train: pd.DataFrame, test: pd.DataFrame, slices: pd.DataFrame) -> dict:
    cfg = churn.load_selected()
    p = churn.predict_proba(churn.fit_model(cfg, train), cfg, test)
    pb = churn.predict_proba(churn.fit_model(RECENCY_BASELINE, train), RECENCY_BASELINE, test)
    y, act = churn.target(test), churn.active_mask(test)
    gain = lambda yy, a, b: roc_auc_score(yy, a) - roc_auc_score(yy, b)
    out = {"model": cfg["name"], "train_cutoffs": [str(t.date()) for t in churn.training_cutoffs(config.TEST_CUTOFF)],
           "n_train": len(train), "n_test": len(test)}
    for name, m in (("all", np.ones(len(y), bool)), ("active", act)):
        out[name] = classification_metrics(y[m], p[m]) | {"roc_auc_ci95": _ci(roc_auc_score, y[m], p[m])}
        out[f"{name}_baseline"] = classification_metrics(y[m], pb[m]) | {"roc_auc_ci95": _ci(roc_auc_score, y[m], pb[m])}
        out[f"{name}_gain_ci95"] = _ci(gain, y[m], p[m], pb[m])
    out["reliability"] = reliability_table(y, p).round(4).to_dict(orient="records")
    rows = []
    for col in slices.columns:
        for val in sorted(slices[col].unique()):
            m = (slices[col] == val).to_numpy()
            both = len(np.unique(y[m])) == 2
            rows.append({"slice": col, "value": val, "n": int(m.sum()), "churn_rate": float(y[m].mean()),
                         "mean_pred": float(p[m].mean()),
                         "roc_auc": float(roc_auc_score(y[m], p[m])) if both else None,
                         "baseline_roc_auc": float(roc_auc_score(y[m], pb[m])) if both else None})
    out["slices"] = rows
    out["_pred"] = p
    return out


def eval_clv(train: pd.DataFrame, test: pd.DataFrame, slices: pd.DataFrame) -> dict:
    cfg = clv.load_selected()
    pred = clv.predict_clv(clv.fit_clv(cfg, train), cfg, test)
    base = clv.predict_clv(None, TRAILING_BASELINE, test)
    y = clv.target(test)
    mae = lambda yy, a: float(np.abs(a - yy).mean())
    sp = lambda yy, a: spearmanr(yy, a).statistic
    out = {"model": cfg["name"], "n_test": len(test),
           "selected": regression_metrics(y, pred) | {"mae_ci95": _ci(mae, y, pred), "spearman_ci95": _ci(sp, y, pred)},
           "baseline": regression_metrics(y, base) | {"mae_ci95": _ci(mae, y, base), "spearman_ci95": _ci(sp, y, base)},
           "mae_gain_ci95": _ci(lambda yy, a, b: mae(yy, b) - mae(yy, a), y, pred, base),
           "spearman_gain_ci95": _ci(lambda yy, a, b: sp(yy, a) - sp(yy, b), y, pred, base)}
    rows = []
    for col in slices.columns:
        for val in sorted(slices[col].unique()):
            m = (slices[col] == val).to_numpy()
            rows.append({"slice": col, "value": val, "n": int(m.sum()), "mean_actual": float(y[m].mean()),
                         "mean_pred": float(pred[m].mean()), "mae": mae(y[m], pred[m]),
                         "baseline_mae": mae(y[m], base[m]),
                         "spearman": float(sp(y[m], pred[m])) if np.ptp(pred[m]) > 0 else None})
    out["slices"] = rows
    out["_pred"] = pred
    return out


def per_user_ndcg(recs: dict, truth: dict, k: int = rec.K) -> pd.Series:
    vals = {}
    for c, items in truth.items():
        hits = [1.0 if i in items else 0.0 for i in recs.get(c, [])[:k]]
        dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / np.log2(r + 2) for r in range(min(len(items), k)))
        vals[c] = dcg / idcg
    return pd.Series(vals)


def eval_recs() -> dict:
    tx = pd.read_parquet(config.PROCESSED_DIR / "customer_transactions.parquet")
    rv = pd.read_parquet(config.PROCESSED_DIR / "reversed_purchases.parquet")
    T = config.TEST_CUTOFF
    hist = history_at(tx, rv, T)
    truth_all, truth_new = rec.build_truth(tx, hist, T)
    n_cat = hist["StockCode"].nunique()
    sel = rec.load_selected()
    pop_cfg = {"name": "popularity", "family": "popularity", "n_neighbors": 0}
    out = {"n_users_all": len(truth_all), "n_users_new": len(truth_new)}
    for track, truth, excl, model_cfg in (("all", truth_all, False, sel["all"]), ("new", truth_new, True, sel["new"])):
        r_model = rec.recommend(rec.fit_recommender(model_cfg, hist, T), list(truth), exclude_seen=excl)
        r_pop = rec.recommend(rec.fit_recommender(pop_cfg, hist, T), list(truth), exclude_seen=excl)
        a, b = per_user_ndcg(r_model, truth), per_user_ndcg(r_pop, truth)
        out[track] = {"model": model_cfg["name"],
                      "selected": rec.ranking_metrics(r_model, truth, catalog_size=n_cat) | {"ndcg_ci95": _ci(np.mean, a.to_numpy())},
                      "popularity": rec.ranking_metrics(r_pop, truth, catalog_size=n_cat) | {"ndcg_ci95": _ci(np.mean, b.to_numpy())},
                      "ndcg_gain_ci95": _ci(lambda x, z: np.mean(x) - np.mean(z), a.to_numpy(), b.reindex(a.index).to_numpy())}
    return out


def eval_forecast() -> tuple[dict, pd.DataFrame]:
    sales = pd.read_parquet(config.PROCESSED_DIR / "transactions_cleaned.parquet")
    series = fc.daily_series(sales)
    sel = fc.load_selected()
    q = {k: tuple(v) for k, v in sel["interval_log_ratio_q10_q90"].items()}
    out, frames = {"origin": str(fc.HOLDOUT_ORIGIN.date()), "horizon_days": 30}, {}
    for name in (sel["name"], "seasonal_naive"):
        f = fc.forecast(name, series, fc.HOLDOUT_ORIGIN, 30)
        f["actual"] = f["date"].map(series).fillna(0.0)
        f["origin"], f["days_ahead"] = fc.HOLDOUT_ORIGIN, (f["date"] - fc.HOLDOUT_ORIGIN).dt.days
        out[name] = {f"h{h}_{k}": v for h in fc.HORIZONS for k, v in fc.horizon_metrics(f, h).items()}
        frames[name] = f
    f = fc.interval_bounds(frames[sel["name"]], q)
    open_ = ~f["closed"]
    inside = (f.loc[open_, "actual"] >= f.loc[open_, "lower"]) & (f.loc[open_, "actual"] <= f.loc[open_, "upper"])
    out["interval_80_coverage"] = float(inside.mean())
    out["model"] = sel["name"]
    f["naive"] = frames["seasonal_naive"]["pred"].to_numpy()
    return out, f


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------


def plot_reliability(table: list[dict]):
    import matplotlib.pyplot as plt
    viz.apply_style()
    t = pd.DataFrame(table)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.AXIS, linewidth=1)
    ax.plot(t["mean_pred"], t["observed"], color=viz.BLUE, marker="o", markersize=5)
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate")
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_title("Churn calibration on TEST")
    return viz.save(fig, "se_churn_reliability")


def plot_churn_slices(rows: list[dict], overall: float):
    import matplotlib.pyplot as plt
    viz.apply_style()
    t = pd.DataFrame(rows).dropna(subset=["roc_auc"])
    t["label"] = t["slice"] + ": " + t["value"] + " (n=" + t["n"].astype(str) + ")"
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(t) + 1))
    ax.scatter(t["baseline_roc_auc"], t["label"], color=viz.MUTED, s=30, label="Recency-only baseline", zorder=3)
    ax.scatter(t["roc_auc"], t["label"], color=viz.BLUE, s=40, label="Selected model", zorder=3)
    ax.axvline(overall, color=viz.INK_2, linewidth=1)
    ax.annotate(f"all customers {overall:.3f}", xy=(overall, len(t) - 0.4), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=viz.INK_2)
    ax.set_xlabel("Test ROC-AUC"); ax.legend(loc="lower left", fontsize=8); ax.grid(axis="y", visible=False)
    ax.set_title("Churn ranking quality by slice (test)")
    return viz.save(fig, "se_churn_slices")


def plot_forecast(f: pd.DataFrame, model: str):
    import matplotlib.pyplot as plt
    viz.apply_style()
    d = f[~f["closed"]]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(d["date"], d["lower"] / 1e3, d["upper"] / 1e3, color=viz.BLUE, alpha=0.15, linewidth=0, label="80% interval")
    ax.plot(d["date"], d["actual"] / 1e3, color=viz.INK_2, linewidth=1.4, marker="o", markersize=3, label="Actual")
    ax.plot(d["date"], d["pred"] / 1e3, color=viz.BLUE, label=f"Forecast ({model})")
    ax.plot(d["date"], d["naive"] / 1e3, color=viz.ORANGE, linewidth=1.2, label="Seasonal naive")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))  # short labels: no overlap
    ax.set_ylabel("£k per day"); ax.legend(loc="upper left", fontsize=9, ncols=2)
    ax.set_title("Holdout: 30 days from 2011-11-09 (Q4 peak)")
    return viz.save(fig, "se_forecast_holdout")


# ------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------


def criteria(res: dict) -> dict:
    """The D27 pass criteria, evaluated mechanically."""
    return {
        "churn_active_auc_gain_ci_excludes_0": res["churn"]["active_gain_ci95"][0] > 0,
        "clv_spearman_gain_ci_excludes_0": res["clv"]["spearman_gain_ci95"][0] > 0,
        "recs_discovery_ndcg_gain_ci_excludes_0": res["recs"]["new"]["ndcg_gain_ci95"][0] > 0,
        "forecast_wape_below_seasonal_naive": res["forecast"][res["forecast"]["model"]]["h30_wape"]
        < res["forecast"]["seasonal_naive"]["h30_wape"],
        "segments_churn_auc_above_0_6": res["segments"]["churn_separation_auc"] > 0.6,
    }


def run() -> dict:
    snaps = pd.read_parquet(config.SNAPSHOTS_PATH)
    train, test = churn.split_frames(snaps, config.TEST_CUTOFF)
    seg_test = test_segments(test)
    slices = slice_columns(test, seg_test)

    res = {"protocol": "D27", "test_cutoff": str(config.TEST_CUTOFF.date())}
    res["churn"] = eval_churn(train, test, slices)
    res["clv"] = eval_clv(train, test, slices)
    seg_rates = pd.Series(churn.target(test)).groupby(seg_test).mean()
    res["segments"] = {"churn_rate_by_segment": seg_rates.round(4).to_dict(),
                       "share_by_segment": pd.Series(seg_test).value_counts(normalize=True).round(4).to_dict(),
                       "churn_separation_auc": seg.churn_separation_auc(test["churn_90d"], pd.Series(seg_test))}
    res["recs"] = eval_recs()
    res["forecast"], fc_frame = eval_forecast()
    res["criteria"] = criteria(res)

    figs = [plot_reliability(res["churn"]["reliability"]),
            plot_churn_slices(res["churn"]["slices"], res["churn"]["all"]["roc_auc"]),
            plot_forecast(fc_frame, res["forecast"]["model"])]
    for k in ("churn", "clv"):
        res[k].pop("_pred")
    REPORT_PATH.write_text(json.dumps(res, indent=2, default=float))
    flat = {"churn_test_roc_auc": res["churn"]["all"]["roc_auc"], "churn_test_active_roc_auc": res["churn"]["active"]["roc_auc"],
            "churn_test_ece": res["churn"]["all"]["ece"], "clv_test_mae": res["clv"]["selected"]["mae"],
            "clv_test_spearman": res["clv"]["selected"]["spearman"], "recs_test_ndcg_new": res["recs"]["new"]["selected"]["ndcg"],
            "recs_test_ndcg_all": res["recs"]["all"]["selected"]["ndcg"],
            "forecast_holdout_wape_30": res["forecast"][res["forecast"]["model"]]["h30_wape"],
            "forecast_interval80_coverage": res["forecast"]["interval_80_coverage"],
            "segments_test_churn_auc": res["segments"]["churn_separation_auc"]}
    with start_run("system_eval", "test_once", params={"protocol": "D27", "test_cutoff": res["test_cutoff"]},
                   data_path=config.SNAPSHOTS_PATH, tags={"stage": "test"}):
        mlflow.log_metrics(flat)
        mlflow.log_dict(res, "system_eval_metrics.json")
        for f in figs:
            mlflow.log_artifact(str(f), "figures")
    print(json.dumps(flat, indent=1, default=float))
    print(json.dumps(res["criteria"], indent=1))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
