"""
validate: data-contract checks on the cleaned tables; returns human-readable failures.

Where it sits:  clean.run_pipeline -> THIS (validate_clean) -> list of failure strings
Inputs:         CleanResult from clean.clean_retail_data
Outputs:        list[str]: empty when every check passes, else one message per broken rule
Concepts:       data contracts / data-quality tests, row-count reconciliation (lineage),
                invariants (properties that must always hold), fail-fast pipelines
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # type-only import: avoids a runtime circular import with clean.py
    from ml.pipeline.clean import CleanResult

# The raw buckets clean_retail_data assigns each row to. Disjoint by construction, so their
# sum must equal raw_rows. Note matched_cancellations is NOT a bucket (those rows are already
# counted inside "cancellations"); customer/guest sales split clean_sales, so not buckets either.
LINEAGE_BUCKETS = (
    "duplicates_removed",
    "non_product_removed",
    "cancellations",
    "invalid_removed",
    "reversed_purchases_removed",
    "clean_sales",
)


def validate_clean(result: CleanResult) -> list[str]:
    """Check every invariant the downstream models rely on. Collects all failures (rather than
    stopping at the first) so one run shows everything that is wrong."""
    # Imported lazily for the same circular-import reason as above.
    from ml.pipeline.clean import is_non_product

    failures: list[str] = []
    sales, cust, canc, prods, rep = (
        result.all_clean,
        result.customer_clean,
        result.cancellations,
        result.products,
        result.report,
    )

    def check(condition: bool, message: str) -> None:
        # Tiny helper: keeps each rule to one readable line below.
        if not condition:
            failures.append(message)

    # --- Lineage: every raw row is accounted for exactly once ---------------------------
    bucket_sum = sum(rep.get(k, 0) for k in LINEAGE_BUCKETS)
    check(
        bucket_sum == rep.get("raw_rows"),
        f"row counts do not reconcile: buckets sum to {bucket_sum}, raw has {rep.get('raw_rows')}",
    )
    check(len(sales) == rep.get("clean_sales"), "all_clean length differs from report")
    check(
        rep.get("customer_sales", 0) + rep.get("guest_sales", 0) == rep.get("clean_sales"),
        "customer + guest sales do not add up to clean sales",
    )

    # --- Sales table: only real, positive merchandise sales -----------------------------
    check(not sales.duplicated().any(), "all_clean contains exact duplicate rows")
    check(bool((sales["Quantity"] > 0).all()), "all_clean has Quantity <= 0")
    check(bool((sales["UnitPrice"] > 0).all()), "all_clean has UnitPrice <= 0")
    check(not sales["Description"].isna().any(), "all_clean has missing Description")
    check(not sales["InvoiceDate"].isna().any(), "all_clean has missing InvoiceDate")
    check(not is_non_product(sales["StockCode"]).any(), "all_clean contains non-product codes")
    check(
        not sales["InvoiceNo"].str.match(r"^[CA]").any(),
        "all_clean contains cancellation (C) or adjustment (A) invoices",
    )
    check(
        bool(np.allclose(sales["TotalPrice"], sales["Quantity"] * sales["UnitPrice"])),
        "TotalPrice != Quantity * UnitPrice",
    )

    # --- Customer subset: exactly the identified part of all_clean ----------------------
    check(not cust["CustomerID"].isna().any(), "customer_clean has missing CustomerID")
    check(
        len(cust) == int(sales["CustomerID"].notna().sum()),
        "customer_clean is not exactly the identified rows of all_clean",
    )

    # --- Cancellations: negative lines from C-invoices only -----------------------------
    check(bool((canc["Quantity"] < 0).all()), "cancellations has Quantity >= 0")
    check(bool(canc["InvoiceNo"].str.startswith("C").all()), "cancellations has non-C invoices")

    # --- Reversed purchases: one per matched cancellation, undone after being placed -----
    rev = result.reversed_purchases
    check(
        len(rev) == rep.get("reversed_purchases_removed") == int(canc["matched_purchase"].sum()),
        "reversed_purchases, report and matched cancellations disagree",
    )
    check(
        bool((rev["reversed_at"] >= rev["InvoiceDate"]).all()),
        "a purchase was reversed by a cancellation that happened before it",
    )

    # --- Product master: one row per sold product, covering all of them -----------------
    check(prods["StockCode"].is_unique, "products has duplicate StockCode")
    check(
        set(prods["StockCode"]) == set(sales["StockCode"]),
        "products does not cover exactly the StockCodes in all_clean",
    )
    check(not prods["Description"].isna().any(), "products has missing Description")

    return failures
