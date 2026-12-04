"""
snapshot: point-in-time customer snapshots: features from history before a cutoff T, labels from
the 90 days after it. One row per (customer, cutoff). The training table for M4-M6.

Where it sits:  `python -m ml.features.snapshot` -> build_all_snapshots -> build_snapshot (per T)
                    -> history_at / _customer_features / _gap_features / _return_features / labels_at
                    -> data/features/snapshots.parquet  -> read by segmentation, churn, CLV models
Inputs:         cleaned tables from M1 (customer_transactions, cancellations, reversed_purchases)
Outputs:        pd.DataFrame [CustomerID, cutoff, split, history_days, *FEATURES, *LABELS]
Concepts:       point-in-time correctness (no peeking past T), target leakage, rolling-origin
                splits, censored observations, missing-value indicators, covariate shift
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ml import config

log = logging.getLogger(__name__)

# Model inputs. `history_days` is deliberately NOT here: it is the same for every customer in a
# snapshot (days from data start to T), so a model would use it as a "which snapshot" id and
# could not extrapolate to later cutoffs it never saw. It stays in the table for analysis.
FEATURES = [
    # recency / tenure
    "recency_days",  # days since last purchase (T minus last purchase day)
    "tenure_days",  # days since first purchase seen in the data
    "first_seen_in_first_month",  # 1 if first seen Dec 2010: tenure is left-censored (EDA C)
    # frequency
    "n_purchase_days",  # distinct days with a purchase
    "n_invoices",  # distinct orders
    "n_invoices_90d",  # orders in [T-90d, T)
    "purchase_days_per_30d",  # n_purchase_days / months observed (rate, comparable across T)
    # monetary
    "monetary",  # total spend before T (£)
    "log_monetary",  # log1p(monetary): tames the heavy tail (EDA B)
    "spend_90d",  # spend in [T-90d, T)
    "spend_prev_90d",  # spend in [T-180d, T-90d)
    "spend_trend",  # log1p(spend_90d) - log1p(spend_prev_90d): >0 growing, <0 shrinking
    "spend_per_30d",  # monetary / months observed (rate, comparable across T)
    "aov",  # average order value (£ per invoice)
    "avg_lines_per_invoice",  # basket breadth
    "distinct_products",  # assortment breadth
    "median_unit_price",  # cheap bulk items vs pricier gifts
    # purchase rhythm (gaps between consecutive purchase days)
    "n_gaps",  # = n_purchase_days - 1; 0 marks "gap features are filled, not observed"
    "is_one_time_buyer",  # 1 if a single purchase day (36% of customers, EDA D)
    "gap_mean",
    "gap_median",
    "gap_std",
    "recency_ratio",  # recency / own median gap: >1 means "overdue" by their own standard
    # market and returns
    "is_uk",  # most frequent country is the UK (vs export, EDA E)
    "has_returned",  # any unmatched return before T (EDA G)
    "return_rate",  # unmatched returned £ / purchased £, clipped to [0, 1]
]
LABELS = ["churn_90d", "revenue_90d"]
KEYS = ["CustomerID", "cutoff", "split"]


# ------------------------------------------------------------------------------------------
# Splits: which cutoffs train which evaluation (D4, D18)
# ------------------------------------------------------------------------------------------


def assign_split(cutoff: pd.Timestamp) -> str:
    """Name the role of a cutoff. `refit` cutoffs only join training for LATER evaluations."""
    if cutoff == config.SCORE_CUTOFF:
        return "score"
    if cutoff == config.TEST_CUTOFF:
        return "test"
    if cutoff == config.VAL_CUTOFF:
        return "val"
    if cutoff + config.HORIZON <= config.VAL_CUTOFF:
        return "train"
    return "refit"


def training_cutoffs(
    eval_cutoff: pd.Timestamp, cutoffs=config.GRID_CUTOFFS, horizon=config.HORIZON
) -> list[pd.Timestamp]:
    """Cutoffs whose labels are fully known at `eval_cutoff`: T + horizon <= eval_cutoff.

    This is the rolling-origin rule. On 2011-06-13 you cannot train on a 2011-04-14 snapshot,
    because its label window runs to 2011-07-13 (the future, from where you stand).
        training_cutoffs(VAL)   -> 01-14, 02-13, 03-15             (model selection)
        training_cutoffs(TEST)  -> 01-14 ... 06-13                 (refit, then test once)
        training_cutoffs(SCORE) -> 01-14 ... 09-11                 (production model)
    """
    return [t for t in cutoffs if t + horizon <= eval_cutoff]


# ------------------------------------------------------------------------------------------
# History and labels
# ------------------------------------------------------------------------------------------


def history_at(
    customer_tx: pd.DataFrame, reversed_purchases: pd.DataFrame, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """All purchase lines visible at time `cutoff` (strictly before it).

    Cleaned sales before T, PLUS purchases that M1 removed because they were reversed, but only
    if the reversal happened at/after T: on day T they were still real orders (D14). Without
    this, a snapshot would "know" about cancellations that had not happened yet.
    """
    before = customer_tx[customer_tx["InvoiceDate"] < cutoff]
    straddling = reversed_purchases[
        (reversed_purchases["InvoiceDate"] < cutoff) & (reversed_purchases["reversed_at"] >= cutoff)
    ]
    # Cast to the sales table's dtypes BEFORE concatenating. In pandas 3, concat no longer ignores
    # empty frames when choosing result dtypes: an empty, untyped frame turns float money columns
    # into `object` and every numeric op downstream fails (np.log1p on object). Real data hid this
    # (every cutoff has some reversals); the unit tests with zero reversals exposed it.
    straddling = straddling.drop(columns="reversed_at").astype(before.dtypes.to_dict())
    hist = pd.concat([before, straddling], ignore_index=True)
    hist = hist[hist["CustomerID"].notna()].copy()
    hist["Date"] = hist["InvoiceDate"].dt.normalize()
    return hist


def labels_at(
    customer_tx: pd.DataFrame,
    customers: pd.Index,
    cutoff: pd.Timestamp,
    horizon: pd.Timedelta = config.HORIZON,
    data_end: pd.Timestamp = config.DATA_END,
) -> pd.DataFrame:
    """Labels from the window [T, T + horizon), using cleaned sales only.

    churn_90d   = 1 if the customer made no purchase in the window, else 0
    revenue_90d = £ spent in the window (0 if none)  -> CLV target
    If the window runs past the end of the data (the scoring snapshot), labels are unknown: <NA>.
    """
    out = pd.DataFrame(index=customers)
    if cutoff + horizon > data_end:
        out["churn_90d"] = pd.array([pd.NA] * len(out), dtype="Int8")
        out["revenue_90d"] = np.nan
        return out

    window = customer_tx[
        (customer_tx["InvoiceDate"] >= cutoff) & (customer_tx["InvoiceDate"] < cutoff + horizon)
    ]
    revenue = window.groupby("CustomerID")["TotalPrice"].sum()
    out["revenue_90d"] = revenue.reindex(customers, fill_value=0.0).astype(float)
    out["churn_90d"] = (~customers.isin(revenue.index)).astype("int8")
    out["churn_90d"] = out["churn_90d"].astype("Int8")
    return out


# ------------------------------------------------------------------------------------------
# Feature blocks (each returns a frame indexed by CustomerID)
# ------------------------------------------------------------------------------------------


def _customer_features(hist: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Recency, tenure, frequency, monetary, basket and market features."""
    g = hist.groupby("CustomerID")
    f = pd.DataFrame(
        {
            "last_date": g["Date"].max(),
            "first_date": g["Date"].min(),
            "n_purchase_days": g["Date"].nunique(),
            "n_invoices": g["InvoiceNo"].nunique(),
            "n_lines": g.size(),
            "monetary": g["TotalPrice"].sum(),
            "distinct_products": g["StockCode"].nunique(),
            "median_unit_price": g["UnitPrice"].median(),
        }
    )
    f["recency_days"] = (cutoff - f["last_date"]).dt.days
    f["tenure_days"] = (cutoff - f["first_date"]).dt.days
    # First seen in the data's first month = possibly a long-standing customer whose earlier
    # history is not in the file (left censoring, EDA C). The model needs to know.
    f["first_seen_in_first_month"] = (
        f["first_date"] < config.DATA_START + pd.DateOffset(months=1)
    ).astype("int8")

    # Rates over the observed span. Floor of 30 days: a customer seen for 2 days would
    # otherwise get a "monthly rate" 15x their actual spend.
    months_observed = np.maximum(f["tenure_days"], 30) / 30
    f["purchase_days_per_30d"] = f["n_purchase_days"] / months_observed
    f["spend_per_30d"] = f["monetary"] / months_observed

    f["log_monetary"] = np.log1p(f["monetary"])
    f["aov"] = f["monetary"] / f["n_invoices"]
    f["avg_lines_per_invoice"] = f["n_lines"] / f["n_invoices"]

    # Fixed look-back windows: unlike all-history totals, these mean the same thing at every
    # cutoff (a total over 44 days vs 284 days does not). If history is shorter than 180 days,
    # spend_prev_90d covers only what exists; `history_days` records how much that is.
    last90 = hist[hist["InvoiceDate"] >= cutoff - config.HORIZON]
    prev90 = hist[
        (hist["InvoiceDate"] >= cutoff - 2 * config.HORIZON)
        & (hist["InvoiceDate"] < cutoff - config.HORIZON)
    ]
    f["spend_90d"] = last90.groupby("CustomerID")["TotalPrice"].sum().reindex(f.index, fill_value=0.0)
    f["spend_prev_90d"] = (
        prev90.groupby("CustomerID")["TotalPrice"].sum().reindex(f.index, fill_value=0.0)
    )
    f["n_invoices_90d"] = (
        last90.groupby("CustomerID")["InvoiceNo"].nunique().reindex(f.index, fill_value=0)
    )
    # Log difference: symmetric for growth/decline and safe at 0 (log1p(0) = 0).
    f["spend_trend"] = np.log1p(f["spend_90d"]) - np.log1p(f["spend_prev_90d"])

    # Market: the customer's MOST FREQUENT country (8 customers appear under two countries).
    top_country = (
        hist.groupby(["CustomerID", "Country"]).size().rename("n").reset_index()
        .sort_values(["CustomerID", "n"], ascending=[True, False])
        .drop_duplicates("CustomerID")
        .set_index("CustomerID")["Country"]
    )
    f["is_uk"] = (top_country.reindex(f.index) == "United Kingdom").astype("int8")
    return f


def _gap_features(hist: pd.DataFrame, recency_days: pd.Series) -> pd.DataFrame:
    """Statistics of the days between a customer's consecutive purchase days.

    Missing-value rule (D19): one-time buyers have no gap at all, and std needs >= 2 gaps.
      - gap_mean / gap_median with no gaps -> the median gap of ALL customers in this history
        (a population prior, computed from data before T only, so no leakage)
      - gap_std with < 2 gaps -> 0
      - n_gaps and is_one_time_buyer flag these rows, so a model can tell "filled" from "seen".
    Logistic regression and K-Means cannot take NaN, so we fill + flag instead of leaving NaN.
    """
    days = hist[["CustomerID", "Date"]].drop_duplicates().sort_values(["CustomerID", "Date"])
    days["gap"] = days.groupby("CustomerID")["Date"].diff().dt.days  # NaN for the first day
    gaps = days.dropna(subset=["gap"])

    stats = gaps.groupby("CustomerID")["gap"].agg(["size", "mean", "median", "std"])
    out = pd.DataFrame(index=recency_days.index)
    out["n_gaps"] = stats["size"].reindex(out.index, fill_value=0).astype(int)

    prior = float(gaps["gap"].median()) if len(gaps) else config.FALLBACK_GAP_DAYS
    out["gap_mean"] = stats["mean"].reindex(out.index).fillna(prior)
    out["gap_median"] = stats["median"].reindex(out.index).fillna(prior)
    out["gap_std"] = stats["std"].reindex(out.index).fillna(0.0)  # std of 1 gap is NaN -> 0
    out["is_one_time_buyer"] = (out["n_gaps"] == 0).astype("int8")
    # Gaps are between distinct days, so gap_median >= 1 and the division is safe.
    out["recency_ratio"] = recency_days / out["gap_median"]
    return out


def _return_features(
    cancellations: pd.DataFrame, cutoff: pd.Timestamp, monetary: pd.Series
) -> pd.DataFrame:
    """Return behavior from UNMATCHED cancellations before T.

    Matched cancellations already deleted their purchase in M1 (D14); counting them here too
    would double-count, and a customer whose only order was reversed would divide by zero.
    """
    ret = cancellations[
        (~cancellations["matched_purchase"])
        & cancellations["CustomerID"].notna()
        & (cancellations["InvoiceDate"] < cutoff)
    ]
    returned = (-ret.groupby("CustomerID")["TotalPrice"].sum()).reindex(monetary.index, fill_value=0.0)
    out = pd.DataFrame(index=monetary.index)
    out["has_returned"] = (returned > 0).astype("int8")
    # Clip at 1: returns of purchases made before the data starts can exceed visible spend.
    out["return_rate"] = (returned / monetary).clip(0, 1)
    return out


# ------------------------------------------------------------------------------------------
# Public builders
# ------------------------------------------------------------------------------------------


def build_snapshot(
    customer_tx: pd.DataFrame,
    cancellations: pd.DataFrame,
    reversed_purchases: pd.DataFrame,
    cutoff: pd.Timestamp | str,
    horizon: pd.Timedelta = config.HORIZON,
    data_end: pd.Timestamp = config.DATA_END,
) -> pd.DataFrame:
    """One row per customer with at least one purchase visible before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    hist = history_at(customer_tx, reversed_purchases, cutoff)
    if hist.empty:
        return pd.DataFrame(columns=KEYS + ["history_days"] + FEATURES + LABELS)

    base = _customer_features(hist, cutoff)
    gaps = _gap_features(hist, base["recency_days"])
    rets = _return_features(cancellations, cutoff, base["monetary"])
    labels = labels_at(customer_tx, base.index, cutoff, horizon, data_end)

    snap = base.join(gaps).join(rets).join(labels)
    snap["cutoff"] = cutoff
    snap["split"] = assign_split(cutoff)
    snap["history_days"] = (cutoff - config.DATA_START).days
    snap = snap.reset_index().rename(columns={"index": "CustomerID"})
    return snap[KEYS + ["history_days"] + FEATURES + LABELS]


def build_all_snapshots(
    customer_tx: pd.DataFrame,
    cancellations: pd.DataFrame,
    reversed_purchases: pd.DataFrame,
    cutoffs=config.ALL_CUTOFFS,
) -> pd.DataFrame:
    """Stack the snapshots of every cutoff into one long table (a customer appears once per T)."""
    frames = [build_snapshot(customer_tx, cancellations, reversed_purchases, t) for t in cutoffs]
    return pd.concat(frames, ignore_index=True)


def load_processed(processed_dir=config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Read the three M1 tables the snapshots need."""
    return {
        "customer_tx": pd.read_parquet(processed_dir / "customer_transactions.parquet"),
        "cancellations": pd.read_parquet(processed_dir / "cancellations.parquet"),
        "reversed_purchases": pd.read_parquet(processed_dir / "reversed_purchases.parquet"),
    }


def summarize(snapshots: pd.DataFrame, reversed_purchases: pd.DataFrame) -> pd.DataFrame:
    """Per-cutoff sanity table: population, base rates, restored reversals (the step eval)."""
    rows = []
    for (cutoff, split), s in snapshots.groupby(["cutoff", "split"], sort=True):
        restored = (
            (reversed_purchases["InvoiceDate"] < cutoff) & (reversed_purchases["reversed_at"] >= cutoff)
        ).sum()
        rows.append(
            {
                "cutoff": cutoff.date(),
                "split": split,
                "customers": len(s),
                "history_days": int(s["history_days"].iloc[0]),
                "churn_rate": s["churn_90d"].astype("Float64").mean(),
                "mean_revenue_90d": s["revenue_90d"].mean(),
                "one_time_share": s["is_one_time_buyer"].mean(),
                # Long-dormant customers are easy "churned" calls that inflate ROC-AUC; M5
                # reports metrics on the recently active slice (recency <= 90 d) too.
                "active_90d_share": (s["recency_days"] <= config.HORIZON_DAYS).mean(),
                "churn_rate_active_90d": s.loc[s["recency_days"] <= config.HORIZON_DAYS, "churn_90d"]
                .astype("Float64").mean(),
                "restored_reversals": int(restored),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    tables = load_processed()
    snapshots = build_all_snapshots(**tables)

    # Contract checks before writing: unique keys and no missing feature values.
    assert not snapshots.duplicated(["CustomerID", "cutoff"]).any(), "duplicate (customer, cutoff)"
    assert not snapshots[FEATURES].isna().any().any(), "NaN in features"

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(config.SNAPSHOTS_PATH, index=False)
    log.info("Saved %s: %d rows, %d features", config.SNAPSHOTS_PATH, len(snapshots), len(FEATURES))
    with pd.option_context("display.width", 140, "display.float_format", "{:,.3f}".format):
        print(summarize(snapshots, tables["reversed_purchases"]).to_string(index=False))
