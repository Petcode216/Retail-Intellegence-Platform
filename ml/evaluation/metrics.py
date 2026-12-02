"""
evaluation.metrics: shared metric functions + bootstrap confidence intervals for every model.

Where it sits:  ml/churn, ml/clv, ml/recommendation, ml/forecasting, M9 system eval -> THIS
Inputs:         numpy-like arrays: y_true and scores / probabilities / predictions
Outputs:        floats (or dicts of floats); (low, high) intervals
Concepts:       ROC-AUC (ranking), PR-AUC (average precision), Brier score and expected
                calibration error (probability quality), MAE/RMSE, Spearman rank correlation,
                top-decile capture, percentile bootstrap confidence intervals
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


# --- Classification (churn) -----------------------------------------------------------------


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE: average |observed rate - mean predicted probability| over equal-width probability
    bins, weighted by bin size. 0 = when the model says 30%, 30% really churn."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Per probability bin: mean prediction vs observed rate (the data behind a reliability plot)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    df = pd.DataFrame({"bin": bins, "y": y, "p": p})
    return df.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


def classification_metrics(y, p) -> dict[str, float]:
    """Ranking quality (ROC-AUC, PR-AUC) + probability quality (Brier, ECE) + base rate."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "ece": expected_calibration_error(y, np.clip(p, 0, 1)),
        "base_rate": float(y.mean()),
        "mean_pred": float(np.clip(p, 0, 1).mean()),
    }


# --- Regression (CLV) -----------------------------------------------------------------------


def top_decile_capture(y, pred, q: float = 0.10) -> float:
    """Share of all actual revenue earned by the customers the model ranks in its top q.

    Business reading: "if we focus on the 10% the model rates highest, we reach X% of next
    quarter's revenue". Random ranking -> ~q; perfect ranking -> the true top-q share.
    """
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    k = max(1, int(np.ceil(q * len(y))))
    top = np.argsort(-pred, kind="stable")[:k]
    return float(y[top].sum() / y.sum()) if y.sum() > 0 else float("nan")


def regression_metrics(y, pred) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        # A constant prediction (e.g. "everyone spends 0") ranks nobody: Spearman is undefined.
        "spearman": float(spearmanr(y, pred).statistic) if np.ptp(pred) > 0 else float("nan"),
        "top_decile_capture": top_decile_capture(y, pred),
        "oracle_top_decile_capture": top_decile_capture(y, y),  # best achievable
        "total_pred_vs_actual": float(pred.sum() / y.sum()) if y.sum() > 0 else float("nan"),
    }


# --- Uncertainty ----------------------------------------------------------------------------


def bootstrap_ci(metric: Callable, *arrays, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for metric(*arrays).

    Resample rows with replacement n_boot times, recompute the metric, take the alpha/2 and
    1 - alpha/2 quantiles. Answers "how much could this number move with a different sample
    of customers?", which matters when comparing two models that differ by 0.01 AUC.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            stats.append(metric(*(a[idx] for a in arrays)))
        except ValueError:  # e.g. a resample with a single class for ROC-AUC
            continue
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
