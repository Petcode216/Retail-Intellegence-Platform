"""
clean: turn raw transactions into analysis-ready tables (sales, customer sales, cancellations,
product master) and persist them as parquet.

Where it sits:  `python -m ml.pipeline.clean` -> run_pipeline
                    -> ingest.load_raw_cached -> clean_retail_data -> validate.validate_clean
                    -> data/processed/*.parquet + clean_report.json
                       (transactions_cleaned, customer_transactions, cancellations, products,
                        reversed_purchases)
Inputs:         raw pd.DataFrame (8 columns, ID columns as str) from ingest
Outputs:        CleanResult (5 DataFrames + a row-count report); parquet files on disk
Concepts:       data lineage / row-count reconciliation, exact deduplication, nullable Int64,
                transaction reversal matching with merge_asof, mode aggregation (product master)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")

# Stock codes that are NOT merchandise: shipping, fees, manual adjustments, vouchers.
# Found by auditing every code that does not match the normal product pattern
# (5 digits + optional letters, e.g. 85123A) in notebook 01 and the M1 probe:
#   POST/DOT/C2 = postage and carriage, M = manual entry, D = discount, S = samples,
#   B = "Adjust bad debt" (the 'A' invoices), BANK CHARGES, AMAZONFEE, CRUK = charity
#   commission, PADS = cushion pads sold at £0.001 (a placeholder, not a real sale).
# Kept on purpose: DCGS*/DCGSS* codes ("DotCom Gift Shop"), which ARE real products.
NON_PRODUCT_CODES = frozenset(
    {"POST", "DOT", "C2", "M", "D", "S", "B", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS"}
)
# Gift vouchers (GIFT_0001_10 ... _50) are money, not products: a prefix rule catches all.
NON_PRODUCT_PREFIXES = ("GIFT_",)


@dataclass
class CleanResult:
    """Everything the pipeline produces, kept together so validation can check them jointly."""

    all_clean: pd.DataFrame  # valid sales incl. guest checkouts -> forecasting, product stats
    customer_clean: pd.DataFrame  # valid sales with a CustomerID -> RFM, churn, CLV, recs
    cancellations: pd.DataFrame  # every cancellation line (+ matched_purchase flag) -> returns
    products: pd.DataFrame  # one row per StockCode: canonical description, typical price
    # Purchases removed because a later cancellation reversed them, with `reversed_at` (the
    # cancellation time). Kept for point-in-time correctness: a snapshot at cutoff T must still
    # SEE a purchase made before T whose cancellation only happened at/after T (M3 restores
    # rows with reversed_at >= T). Median purchase->cancellation lag is ~9 days, p90 ~70 days.
    reversed_purchases: pd.DataFrame
    # Row-count lineage: how many raw rows ended in each bucket. The buckets are disjoint and
    # must sum to raw_rows (checked in validate.py). This is how you prove no row vanished.
    report: dict[str, int] = field(default_factory=dict)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types and text so later comparisons (dedupe, code lookups) are exact."""
    data = df.copy()

    # Strip stray spaces; upper-case StockCode so "85123a" and "85123A" are one product.
    data["InvoiceNo"] = data["InvoiceNo"].astype(str).str.strip()
    data["StockCode"] = data["StockCode"].astype(str).str.strip().str.upper()
    # Description: strip but keep missing values missing. (In pandas 3, .str methods keep NaN
    # as NaN; in pandas 2, astype(str) turned NaN into the literal string "nan".)
    data["Description"] = data["Description"].str.strip()
    data["Country"] = data["Country"].astype(str).str.strip()

    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
    # CustomerID arrives as float (12346.0) because NaN forces float in numpy. "Int64" (capital
    # I) is pandas' nullable integer: whole numbers plus <NA>, so IDs print as 12346, not 12346.0.
    data["CustomerID"] = data["CustomerID"].astype("Int64")
    return data


def is_non_product(stock_codes: pd.Series) -> pd.Series:
    """Boolean mask: True where the stock code is a fee/adjustment/voucher, not merchandise."""
    return stock_codes.isin(NON_PRODUCT_CODES) | stock_codes.str.startswith(NON_PRODUCT_PREFIXES)


def match_exact_cancellations(
    purchases: pd.DataFrame, cancellations: pd.DataFrame
) -> tuple[pd.Index, pd.Index]:
    """Pair each cancellation with the purchase line it fully reverses.

    A cancellation of -Q units of product P by customer C is paired with the MOST RECENT earlier
    purchase of exactly +Q units of P by C. Such a pair is an order that was placed and then
    undone; keeping the purchase would count revenue that never happened (the 80,995-unit
    £168k order on 2011-12-09 is cancelled minutes later).

    Not paired (left alone): partial returns (quantities differ), guest cancellations (no
    CustomerID to match on), and cancellations of purchases made before the data starts.

    Returns:
        (index of purchase rows that were reversed, index of cancellation rows that matched),
        aligned pairwise: position i of both indexes is one purchase/cancellation pair.
    """
    # Only customer-identified lines can be matched reliably.
    cust_cancels = cancellations.dropna(subset=["CustomerID"])
    cust_buys = purchases.dropna(subset=["CustomerID"])
    if cust_cancels.empty or cust_buys.empty:
        return pd.Index([]), pd.Index([])

    # Build a common matching key: absolute quantity (cancellations are negative).
    left = cust_cancels.assign(abs_qty=-cust_cancels["Quantity"], cancel_idx=cust_cancels.index)
    right = cust_buys.assign(abs_qty=cust_buys["Quantity"], buy_idx=cust_buys.index)
    left = left[["InvoiceDate", "CustomerID", "StockCode", "abs_qty", "cancel_idx"]]
    right = right[["InvoiceDate", "CustomerID", "StockCode", "abs_qty", "buy_idx"]].rename(
        columns={"InvoiceDate": "buy_date"}
    )

    # merge_asof = "as-of join": for each left row, take the closest right row whose time is
    # <= the left time (direction="backward"), within groups that share all the `by` keys.
    # Both sides must be sorted by their time column.
    paired = pd.merge_asof(
        left.sort_values("InvoiceDate"),
        right.sort_values("buy_date"),
        left_on="InvoiceDate",
        right_on="buy_date",
        by=["CustomerID", "StockCode", "abs_qty"],
        direction="backward",
    ).dropna(subset=["buy_idx"])

    # merge_asof is many-to-one: two cancellations can grab the same purchase. A purchase can
    # only be undone once, so keep the earliest cancellation per purchase; later duplicates
    # stay unmatched (they remain plain returns in the cancellations table).
    paired = paired.sort_values("InvoiceDate").drop_duplicates(subset="buy_idx", keep="first")

    return pd.Index(paired["buy_idx"].astype(int)), pd.Index(paired["cancel_idx"].astype(int))


def build_product_master(sales: pd.DataFrame) -> pd.DataFrame:
    """One row per StockCode with a canonical description and price summary.

    645 stock codes appear with more than one description (typos, renames), so we pick the
    MODE (most frequent description) as the canonical name. Ties resolve alphabetically, which
    keeps the result deterministic across runs.
    """
    canonical = (
        sales.groupby(["StockCode", "Description"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["StockCode", "n", "Description"], ascending=[True, False, True])
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
    )
    stats = sales.groupby("StockCode").agg(
        unit_price_median=("UnitPrice", "median"),
        n_lines=("InvoiceNo", "size"),
        quantity_sold=("Quantity", "sum"),
        revenue=("TotalPrice", "sum"),
        first_sold=("InvoiceDate", "min"),
        last_sold=("InvoiceDate", "max"),
    )
    return stats.join(canonical).reset_index()[
        [
            "StockCode",
            "Description",
            "unit_price_median",
            "n_lines",
            "quantity_sold",
            "revenue",
            "first_sold",
            "last_sold",
        ]
    ]


def clean_retail_data(raw: pd.DataFrame) -> CleanResult:
    """Apply the cleaning rules in a fixed order, counting rows removed at each stage.

    Every raw row lands in exactly ONE bucket:
        duplicates | non_product | cancellations | invalid | reversed | clean sales
    so their counts must sum to the raw row count (checked in validate.py).
    """
    report: dict[str, int] = {"raw_rows": len(raw)}
    data = standardize(raw)

    # 1. Exact duplicates: the same line recorded twice (all 8 columns identical). They inflate
    #    revenue, purchase frequency and product co-occurrence. Done after standardize so that
    #    " 85123A" and "85123A" count as the same line.
    dup_mask = data.duplicated(keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    data = data[~dup_mask]

    # 2. Non-product codes (postage, fees, vouchers...). Removed from sales AND cancellations,
    #    since a cancelled postage charge is not a product return either.
    np_mask = is_non_product(data["StockCode"])
    report["non_product_removed"] = int(np_mask.sum())
    data = data[~np_mask]

    # 3. Cancellations: invoice numbers starting with "C" (all have negative quantity).
    is_cancel = data["InvoiceNo"].str.startswith("C")
    cancellations = data[is_cancel].copy()
    data = data[~is_cancel]
    report["cancellations"] = len(cancellations)

    # 4. Invalid lines among the rest: zero/negative quantity or price, or no description.
    #    These are stock adjustments ("damaged", "check", "thrown away"), not sales; notebook
    #    01 showed all 1,336 non-cancellation Quantity<=0 rows have price 0 and no customer.
    invalid = (
        (data["Quantity"] <= 0) | (data["UnitPrice"] <= 0) | data["Description"].isna()
    )
    report["invalid_removed"] = int(invalid.sum())
    sales = data[~invalid].copy()

    # 5. Remove purchases that a later cancellation fully reversed (see the function docstring).
    reversed_idx, matched_cancel_idx = match_exact_cancellations(sales, cancellations)
    report["reversed_purchases_removed"] = len(reversed_idx)
    # Keep the removed lines (with when they were undone) before dropping them from sales.
    # The two indexes are aligned pairwise, so .to_numpy() copies dates position by position.
    reversed_purchases = sales.loc[reversed_idx].copy()
    reversed_purchases["reversed_at"] = (
        cancellations.loc[matched_cancel_idx, "InvoiceDate"].to_numpy()
    )
    reversed_purchases["TotalPrice"] = (
        reversed_purchases["Quantity"] * reversed_purchases["UnitPrice"]
    )
    sales = sales.drop(index=reversed_idx)
    cancellations["matched_purchase"] = cancellations.index.isin(matched_cancel_idx)

    # 6. Line revenue. Cancellations keep their negative sign (negative revenue = money back).
    sales["TotalPrice"] = sales["Quantity"] * sales["UnitPrice"]
    cancellations["TotalPrice"] = cancellations["Quantity"] * cancellations["UnitPrice"]

    # 7. Customer-identified subset. Guests (no CustomerID, ~25% of lines) are real sales and
    #    stay in all_clean for revenue forecasting, but customer models need an identity.
    customer_clean = sales[sales["CustomerID"].notna()].copy()

    report["clean_sales"] = len(sales)
    report["customer_sales"] = len(customer_clean)
    report["guest_sales"] = len(sales) - len(customer_clean)
    report["matched_cancellations"] = int(cancellations["matched_purchase"].sum())

    sales = sales.sort_values("InvoiceDate").reset_index(drop=True)
    customer_clean = customer_clean.sort_values("InvoiceDate").reset_index(drop=True)
    cancellations = cancellations.sort_values("InvoiceDate").reset_index(drop=True)

    return CleanResult(
        all_clean=sales,
        customer_clean=customer_clean,
        cancellations=cancellations,
        products=build_product_master(sales),
        reversed_purchases=reversed_purchases.sort_values("InvoiceDate").reset_index(drop=True),
        report=report,
    )


def run_pipeline(
    raw_path: Path | str | None = None,
    output_dir: Path | str = PROCESSED_DIR,
) -> CleanResult:
    """End to end: load (cached) raw data, clean, validate, write parquet + report."""
    # Imported here, not at module top: validate.py imports CleanResult from this module, and
    # a top-level import in both directions would be a circular import.
    from ml.pipeline.ingest import RAW_PATH, load_raw_cached
    from ml.pipeline.validate import validate_clean

    raw = load_raw_cached(raw_path or RAW_PATH)
    result = clean_retail_data(raw)

    # Fail fast: never write tables that broke a data contract.
    failures = validate_clean(result)
    if failures:
        raise ValueError("Validation failed:\n- " + "\n- ".join(failures))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "transactions_cleaned.parquet": result.all_clean,
        "customer_transactions.parquet": result.customer_clean,
        "cancellations.parquet": result.cancellations,
        "products.parquet": result.products,
        "reversed_purchases.parquet": result.reversed_purchases,
    }
    for name, frame in outputs.items():
        frame.to_parquet(out_dir / name, index=False)
        log.info("Saved %-30s %8d rows", name, len(frame))

    (out_dir / "clean_report.json").write_text(json.dumps(result.report, indent=2))
    for key, value in result.report.items():
        log.info("%-28s %10s", key, f"{value:,}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_pipeline()
