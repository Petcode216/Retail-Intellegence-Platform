"""
test_features: point-in-time snapshot rules: no leakage, exact label windows, reversal restore,
unmatched-only returns, filled + flagged gap features, split rules.

Where it sits:  `uv run pytest` -> THIS -> ml.features.snapshot, ml.config
Inputs:         tiny hand-built cleaned-style tables (one scenario per test)
Outputs:        pass/fail
Concepts:       leakage tests (the future must not change features), boundary tests ([T, T+90d)),
                invariants (one row per key, no NaN), rolling-origin split rules
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import config
from ml.features.snapshot import (
    FEATURES,
    assign_split,
    build_all_snapshots,
    build_snapshot,
    training_cutoffs,
)

T = pd.Timestamp("2011-06-13")
DAY = pd.Timedelta(days=1)

TX_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
              "CustomerID", "Country", "TotalPrice"]


def line(cust, when, price=10.0, qty=1, code="A", country="United Kingdom", inv=None):
    """One cleaned sales line. Invoice number defaults to a unique value per (cust, time)."""
    when = pd.Timestamp(when)
    return {
        "InvoiceNo": inv or f"{cust}-{when:%Y%m%d%H%M}",
        "StockCode": code, "Description": f"PRODUCT {code}", "Quantity": qty,
        "InvoiceDate": when, "UnitPrice": price, "CustomerID": cust, "Country": country,
        "TotalPrice": qty * price,
    }


def tx(*rows) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=TX_COLUMNS)
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def cancels(*rows) -> pd.DataFrame:
    """Cancellation lines: rows are (cust, when, value_gbp_positive, matched)."""
    data = [
        {**line(c, w, price=v, qty=-1, inv=f"C{c}-{pd.Timestamp(w):%Y%m%d}"), "matched_purchase": m}
        for c, w, v, m in rows
    ]
    df = pd.DataFrame(data, columns=TX_COLUMNS + ["matched_purchase"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["matched_purchase"] = df["matched_purchase"].astype(bool)
    return df


def reversed_(*rows) -> pd.DataFrame:
    """Reversed purchases: rows are (cust, when, price, reversed_at)."""
    df = tx(*[line(c, w, price=p) for c, w, p, _ in rows])
    df["reversed_at"] = pd.to_datetime([r[3] for r in rows]) if rows else pd.Series(dtype="datetime64[ns]")
    return df


def snap(customer_tx, canc=None, rev=None, cutoff=T, **kw) -> pd.DataFrame:
    """Build one snapshot, indexed by CustomerID for easy lookups."""
    out = build_snapshot(customer_tx, canc if canc is not None else cancels(),
                         rev if rev is not None else reversed_(), cutoff, **kw)
    return out.set_index("CustomerID")


# --- Population ---------------------------------------------------------------------------


def test_only_customers_with_history_before_cutoff_are_included():
    s = snap(tx(line(1, T - 10 * DAY), line(2, T + 5 * DAY)))
    assert list(s.index) == [1]


# --- Leakage: the future must never change features ---------------------------------------


def test_purchase_at_cutoff_changes_labels_but_not_features():
    past = [line(1, T - 40 * DAY, price=20), line(1, T - 10 * DAY, price=5)]
    before = snap(tx(*past))
    after = snap(tx(*past, line(1, T, price=999)))  # exactly at T = first moment of the future
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert before.loc[1, "churn_90d"] == 1 and after.loc[1, "churn_90d"] == 0
    assert after.loc[1, "revenue_90d"] == 999


def test_purchase_just_before_cutoff_is_history():
    s = snap(tx(line(1, T - 40 * DAY), line(1, T - pd.Timedelta(minutes=1))))
    assert s.loc[1, "recency_days"] == 1  # last purchase day is T - 1 day
    assert s.loc[1, "n_purchase_days"] == 2


# --- Label window boundaries [T, T + 90d) ---------------------------------------------------


@pytest.mark.parametrize(
    "offset, churn, revenue",
    [
        (config.HORIZON, 1, 0.0),  # exactly T + 90d: outside the window
        (config.HORIZON - pd.Timedelta(minutes=1), 0, 7.0),  # last minute inside
    ],
)
def test_label_window_is_half_open(offset, churn, revenue):
    s = snap(tx(line(1, T - 10 * DAY), line(1, T + offset, price=7.0)))
    assert s.loc[1, "churn_90d"] == churn
    assert s.loc[1, "revenue_90d"] == pytest.approx(revenue)


def test_scoring_snapshot_has_unknown_labels():
    # When the window runs past the end of the data, labels must be <NA>, not "churned".
    s = snap(tx(line(1, T - 10 * DAY)), data_end=T + 30 * DAY)
    assert pd.isna(s.loc[1, "churn_90d"]) and np.isnan(s.loc[1, "revenue_90d"])


# --- Reversed purchases (D14) ---------------------------------------------------------------


def test_purchase_reversed_after_cutoff_is_restored_in_history():
    rev = reversed_((1, T - 5 * DAY, 100.0, T + 2 * DAY))  # on day T it was still a real order
    s = snap(tx(line(1, T - 30 * DAY, price=10.0)), rev=rev)
    assert s.loc[1, "monetary"] == pytest.approx(110.0)


def test_purchase_reversed_exactly_at_cutoff_is_restored():
    # Boundary of the `reversed_at >= T` rule: a reversal AT T has not happened yet "before T".
    rev = reversed_((1, T - 5 * DAY, 100.0, T))
    s = snap(tx(line(1, T - 30 * DAY, price=10.0)), rev=rev)
    assert s.loc[1, "monetary"] == pytest.approx(110.0)


def test_purchase_reversed_before_cutoff_stays_removed():
    rev = reversed_((1, T - 5 * DAY, 100.0, T - 1 * DAY))
    s = snap(tx(line(1, T - 30 * DAY, price=10.0)), rev=rev)
    assert s.loc[1, "monetary"] == pytest.approx(10.0)


def test_customer_whose_only_order_was_reversed_before_cutoff_is_absent():
    rev = reversed_((2, T - 5 * DAY, 100.0, T - 4 * DAY))  # like customer 12346
    s = snap(tx(line(1, T - 30 * DAY)), rev=rev)
    assert 2 not in s.index


# --- Returns: unmatched only, before T, clipped ----------------------------------------------


def test_return_features_use_unmatched_cancellations_before_cutoff():
    canc = cancels(
        (1, T - 3 * DAY, 500.0, False),  # unmatched, > spend -> rate clipped to 1
        (2, T - 3 * DAY, 500.0, True),  # matched: already handled in M1, ignored here
        (3, T + 3 * DAY, 5.0, False),  # after T: the future, ignored
    )
    s = snap(tx(line(1, T - 10 * DAY), line(2, T - 10 * DAY), line(3, T - 10 * DAY)), canc=canc)
    assert s.loc[1, "has_returned"] == 1 and s.loc[1, "return_rate"] == 1.0
    assert s.loc[2, "has_returned"] == 0 and s.loc[2, "return_rate"] == 0.0
    assert s.loc[3, "has_returned"] == 0


# --- Gap features: filled + flagged (D19) ----------------------------------------------------


def test_one_time_buyer_gets_population_median_gap_and_flags():
    s = snap(tx(
        line(1, T - 50 * DAY),  # one-time buyer
        line(2, T - 60 * DAY), line(2, T - 50 * DAY), line(2, T - 20 * DAY),  # gaps 10, 30
    ))
    assert s.loc[1, "is_one_time_buyer"] == 1 and s.loc[1, "n_gaps"] == 0
    assert s.loc[1, "gap_median"] == pytest.approx(20.0)  # median of all gaps before T
    assert s.loc[1, "gap_std"] == 0.0
    assert s.loc[1, "recency_ratio"] == pytest.approx(50 / 20)
    assert s.loc[2, "gap_std"] == pytest.approx(np.std([10, 30], ddof=1))


# --- Other features ------------------------------------------------------------------------


def test_spend_windows_split_last_and_previous_90_days():
    s = snap(tx(line(1, T - 100 * DAY, price=50.0), line(1, T - 10 * DAY, price=5.0)))
    assert s.loc[1, "spend_90d"] == pytest.approx(5.0)
    assert s.loc[1, "spend_prev_90d"] == pytest.approx(50.0)
    assert s.loc[1, "spend_trend"] < 0  # spending less than before


def test_market_uses_most_frequent_country():
    s = snap(tx(line(1, T - 9 * DAY, country="Germany"), line(1, T - 8 * DAY, country="Germany"),
                line(1, T - 7 * DAY)))
    assert s.loc[1, "is_uk"] == 0


def test_first_month_customers_are_flagged_as_left_censored():
    s = snap(tx(line(1, "2010-12-05"), line(2, "2011-02-01")))
    assert s.loc[1, "first_seen_in_first_month"] == 1 and s.loc[2, "first_seen_in_first_month"] == 0


# --- Table-level invariants ----------------------------------------------------------------


def test_stacked_snapshots_have_unique_keys_and_no_missing_features():
    data = tx(line(1, "2011-01-03"), line(1, "2011-02-20"), line(2, "2011-03-01"),
              line(3, "2011-05-01"), line(1, "2011-05-20"))
    out = build_all_snapshots(data, cancels(), reversed_(),
                              cutoffs=(pd.Timestamp("2011-03-15"), T))
    assert not out.duplicated(["CustomerID", "cutoff"]).any()
    assert not out[FEATURES].isna().any().any()
    assert set(out["split"]) == {"train", "val"}


# --- Split rules (D4, D18) ------------------------------------------------------------------


def test_training_cutoffs_follow_the_rolling_origin_rule():
    dates = lambda ts: [str(t.date()) for t in ts]
    assert dates(training_cutoffs(config.VAL_CUTOFF)) == ["2011-01-14", "2011-02-13", "2011-03-15"]
    assert dates(training_cutoffs(config.TEST_CUTOFF))[-1] == "2011-06-13"
    assert dates(training_cutoffs(config.SCORE_CUTOFF))[-1] == "2011-09-11"
    # No training label window may reach past the evaluation cutoff.
    for t in training_cutoffs(config.TEST_CUTOFF):
        assert t + config.HORIZON <= config.TEST_CUTOFF


def test_split_names():
    assert assign_split(pd.Timestamp("2011-02-13")) == "train"
    assert assign_split(pd.Timestamp("2011-04-14")) == "refit"  # labels end after val cutoff
    assert assign_split(config.VAL_CUTOFF) == "val"
    assert assign_split(config.TEST_CUTOFF) == "test"
    assert assign_split(config.SCORE_CUTOFF) == "score"
