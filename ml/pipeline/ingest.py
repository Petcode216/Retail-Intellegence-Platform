"""
ingest: load the raw UCI Online Retail Excel file into a typed DataFrame, with a parquet cache.

Where it sits:  clean.run_pipeline -> THIS (load_raw_cached) -> pandas.read_excel / read_parquet
Inputs:         path to data/raw/Online Retail.xlsx (str | Path); optional cache path
Outputs:        pd.DataFrame with the 8 raw columns; InvoiceNo/StockCode/Description as str
Concepts:       mixed-type object columns, explicit dtypes on read, parquet (columnar + typed),
                cache invalidation by modification time (mtime)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# Paths are relative to the repo root: run commands from there (`uv run python -m ...`).
RAW_PATH = Path("data/raw/Online Retail.xlsx")
CACHE_PATH = Path("data/interim/raw.parquet")

# Why explicit dtypes: Excel stores a normal invoice number as a NUMBER (536365) but a
# cancellation as TEXT ("C536379"). Left alone, pandas builds an `object` column that holds
# both int and str. Parquet stores exactly one type per column, so writing that column fails
# ("Could not convert 'C536379' ... to int64"). StockCode has the same mix (71053 vs "85123A").
# Reading them as str up front fixes the type once, at the system boundary.
RAW_DTYPES = {"InvoiceNo": str, "StockCode": str, "Description": str}

# The schema we expect from the UCI file. Checked on load so a wrong or renamed file fails
# loudly here instead of producing a confusing KeyError three modules later.
EXPECTED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def load_raw_data(filepath: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read the raw Excel file with fixed dtypes and verify its columns.

    Slow (~25 s for 542k rows): Excel is a zipped XML format parsed cell by cell.
    Prefer `load_raw_cached`, which pays this cost once.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {path}. Download the UCI Online Retail dataset "
            "(doi 10.24432/C5BW33) to data/raw/."
        )

    log.info("Reading Excel %s (slow, ~25 s)...", path)
    df = pd.read_excel(path, dtype=RAW_DTYPES)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {sorted(missing)}")

    log.info("Loaded raw dataset with shape %s", df.shape)
    # Return columns in a fixed order so downstream code never depends on file layout.
    return df[EXPECTED_COLUMNS]


def load_raw_cached(
    raw_path: Path | str = RAW_PATH,
    cache_path: Path | str = CACHE_PATH,
) -> pd.DataFrame:
    """Return the raw data, reading the parquet cache when it is still valid.

    Cache rule (mtime invalidation): the cache is valid when it exists AND is at least as new
    as the Excel file. If someone replaces the Excel file, its mtime becomes newer, the cache
    is considered stale, and we rebuild it. If the Excel file is absent but a cache exists
    (e.g. on a machine that only has the cache), we use the cache.
    """
    raw_path, cache_path = Path(raw_path), Path(cache_path)

    cache_is_fresh = cache_path.exists() and (
        not raw_path.exists() or cache_path.stat().st_mtime >= raw_path.stat().st_mtime
    )
    if cache_is_fresh:
        log.info("Reading cached raw data %s", cache_path)
        return pd.read_parquet(cache_path)

    df = load_raw_data(raw_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    log.info("Wrote raw cache %s", cache_path)
    return df


if __name__ == "__main__":
    # `uv run python -m ml.pipeline.ingest` builds (or refreshes) the cache only.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_raw_cached()
