"""
test_clean: unit tests for the cleaning rules and the validation contract.

Where it sits:  `uv run pytest` -> THIS -> ml.pipeline.clean / ml.pipeline.validate
Inputs:         tiny hand-built raw DataFrames (one scenario per test, no Excel, no disk)
Outputs:        pass/fail per rule
Concepts:       unit tests with synthetic fixtures, arrange-act-assert, testing invariants
                (row-count reconciliation) not just examples, factory helper for test data
"""

from __future__ import annotations

import pandas as pd
import pytest

from ml.pipeline.clean import clean_retail_data, is_non_product
from ml.pipeline.validate import validate_clean

# Default values for a valid sale line; each test overrides only the fields it cares about.
# This "factory" pattern keeps every scenario short and makes the relevant field obvious.
BASE_ROW = {
    "InvoiceNo": "536365",
    "StockCode": "85123A",
    "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
    "Quantity": 6,
    "InvoiceDate": "2011-01-10 08:26",
    "UnitPrice": 2.55,
    "CustomerID": 17850.0,  # float, like the raw Excel column
    "Country": "United Kingdom",
}


def make_raw(*overrides: dict) -> pd.DataFrame:
    """Build a raw-shaped DataFrame: one row per override dict merged onto BASE_ROW."""
    rows = [{**BASE_ROW, **o} for o in overrides]
    df = pd.DataFrame(rows)
    # format="ISO8601": scenarios mix "2011-01-12" and "2011-01-10 09:00". Since pandas 2,
    # to_datetime infers ONE format from the first value and fails on the others otherwise.
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="ISO8601")
    return df


def assert_valid(result) -> None:
    """Every scenario must also satisfy the full data contract, not just its own assertion."""
    assert validate_clean(result) == []


# --- Deduplication -----------------------------------------------------------------------


def test_exact_duplicates_removed_once():
    raw = make_raw({}, {}, {"InvoiceNo": "536366"})  # rows 0 and 1 identical
    result = clean_retail_data(raw)
    assert result.report["duplicates_removed"] == 1
    assert len(result.all_clean) == 2
    assert_valid(result)


def test_duplicates_detected_after_whitespace_normalization():
    # " 85123A" and "85123A" are the same product: standardize runs before dedupe.
    raw = make_raw({}, {"StockCode": " 85123a "})
    result = clean_retail_data(raw)
    assert result.report["duplicates_removed"] == 1


# --- Non-product codes -------------------------------------------------------------------


@pytest.mark.parametrize("code", ["POST", "DOT", "C2", "M", "D", "BANK CHARGES", "GIFT_0001_20"])
def test_non_product_codes_removed(code):
    raw = make_raw({}, {"StockCode": code, "InvoiceNo": "536400"})
    result = clean_retail_data(raw)
    assert code not in set(result.all_clean["StockCode"])
    assert result.report["non_product_removed"] == 1
    assert_valid(result)


def test_dotcom_gift_shop_products_are_kept():
    # DCGSS* codes look odd but are real products (party bags), so they must survive.
    assert not is_non_product(pd.Series(["DCGSSGIRL", "DCGS0003", "85123A"])).any()


# --- Cancellations -----------------------------------------------------------------------


def test_cancellations_split_into_own_table():
    raw = make_raw(
        {},
        {"InvoiceNo": "C536379", "StockCode": "22556", "Quantity": -2, "InvoiceDate": "2011-01-11"},
    )
    result = clean_retail_data(raw)
    assert len(result.cancellations) == 1
    assert not result.all_clean["InvoiceNo"].str.startswith("C").any()
    assert result.cancellations["TotalPrice"].iloc[0] < 0  # money back keeps its sign
    assert_valid(result)


def test_exact_cancellation_removes_the_reversed_purchase():
    # Customer buys 6, later cancels exactly 6 of the same product: the order never happened.
    raw = make_raw(
        {},
        {"InvoiceNo": "C536379", "Quantity": -6, "InvoiceDate": "2011-01-10 09:00"},
    )
    result = clean_retail_data(raw)
    assert len(result.all_clean) == 0
    assert result.report["reversed_purchases_removed"] == 1
    assert bool(result.cancellations["matched_purchase"].iloc[0])
    # The removed line is kept aside with WHEN it was undone, for point-in-time snapshots (M3).
    assert len(result.reversed_purchases) == 1
    assert result.reversed_purchases["reversed_at"].iloc[0] == pd.Timestamp("2011-01-10 09:00")
    assert_valid(result)


def test_partial_cancellation_keeps_the_purchase():
    # Cancelling 2 of 6 is a partial return, not a reversal: the purchase stays.
    raw = make_raw({}, {"InvoiceNo": "C536379", "Quantity": -2, "InvoiceDate": "2011-01-11"})
    result = clean_retail_data(raw)
    assert len(result.all_clean) == 1
    assert not bool(result.cancellations["matched_purchase"].iloc[0])


def test_cancellation_before_purchase_is_not_matched():
    # merge_asof looks BACKWARD in time: a cancellation cannot undo a later purchase.
    raw = make_raw(
        {"InvoiceDate": "2011-02-01"},
        {"InvoiceNo": "C536379", "Quantity": -6, "InvoiceDate": "2011-01-05"},
    )
    result = clean_retail_data(raw)
    assert len(result.all_clean) == 1
    assert result.report["reversed_purchases_removed"] == 0


def test_one_purchase_is_reversed_at_most_once():
    # Two identical cancellations, one purchase: only one pairing is possible.
    raw = make_raw(
        {},
        {"InvoiceNo": "C536379", "Quantity": -6, "InvoiceDate": "2011-01-10 09:00"},
        {"InvoiceNo": "C536380", "Quantity": -6, "InvoiceDate": "2011-01-10 10:00"},
    )
    result = clean_retail_data(raw)
    assert result.report["reversed_purchases_removed"] == 1
    assert result.cancellations["matched_purchase"].sum() == 1
    assert_valid(result)


def test_guest_cancellation_is_never_matched():
    # No CustomerID on either side: we cannot know it reverses that purchase.
    raw = make_raw(
        {"CustomerID": None},
        {"InvoiceNo": "C536379", "Quantity": -6, "CustomerID": None, "InvoiceDate": "2011-01-11"},
    )
    result = clean_retail_data(raw)
    assert len(result.all_clean) == 1


# --- Invalid lines -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"UnitPrice": 0.0},
        {"UnitPrice": -11062.06},
        {"Quantity": -3, "UnitPrice": 0.0, "Description": "damaged"},  # stock adjustment
        {"Description": None},
    ],
)
def test_invalid_lines_removed(override):
    raw = make_raw({}, {"InvoiceNo": "536500", **override})
    result = clean_retail_data(raw)
    assert result.report["invalid_removed"] == 1
    assert len(result.all_clean) == 1
    assert_valid(result)


# --- Outputs -----------------------------------------------------------------------------


def test_customer_table_excludes_guests_but_all_clean_keeps_them():
    raw = make_raw({}, {"InvoiceNo": "536366", "CustomerID": None})
    result = clean_retail_data(raw)
    assert len(result.all_clean) == 2
    assert len(result.customer_clean) == 1
    assert result.report["guest_sales"] == 1
    # Nullable integer IDs: 17850, not 17850.0
    assert str(result.customer_clean["CustomerID"].dtype) == "Int64"


def test_total_price_is_quantity_times_price():
    result = clean_retail_data(make_raw({"Quantity": 4, "UnitPrice": 2.5}))
    assert result.all_clean["TotalPrice"].iloc[0] == pytest.approx(10.0)


def test_product_master_uses_most_frequent_description():
    raw = make_raw(
        {"InvoiceNo": "1", "Description": "HEART HOLDER"},
        {"InvoiceNo": "2", "Description": "HEART HOLDER"},
        {"InvoiceNo": "3", "Description": "HEART HOLDR"},  # typo variant, rarer
    )
    products = clean_retail_data(raw).products
    assert len(products) == 1
    assert products["Description"].iloc[0] == "HEART HOLDER"


def test_row_counts_reconcile_on_a_mixed_batch():
    # One of everything: the lineage buckets must still sum to the raw row count.
    raw = make_raw(
        {},  # clean sale (later reversed)
        {},  # duplicate
        {"InvoiceNo": "536401", "StockCode": "POST"},  # non-product
        {"InvoiceNo": "536402", "UnitPrice": 0.0},  # invalid
        {"InvoiceNo": "C536403", "Quantity": -6, "InvoiceDate": "2011-01-12"},  # reverses row 0
        {"InvoiceNo": "536404", "StockCode": "22423", "CustomerID": None},  # guest sale
    )
    result = clean_retail_data(raw)
    rep = result.report
    assert rep["raw_rows"] == 6
    assert rep["duplicates_removed"] == 1
    assert rep["non_product_removed"] == 1
    assert rep["invalid_removed"] == 1
    assert rep["cancellations"] == 1
    assert rep["reversed_purchases_removed"] == 1
    assert rep["clean_sales"] == 1
    assert_valid(result)


# --- The validator itself must catch broken data -----------------------------------------


def test_validator_reports_broken_invariants():
    result = clean_retail_data(make_raw({}, {"InvoiceNo": "536366"}))
    result.all_clean.loc[0, "Quantity"] = -1  # corrupt after cleaning
    failures = validate_clean(result)
    assert any("Quantity <= 0" in f for f in failures)
