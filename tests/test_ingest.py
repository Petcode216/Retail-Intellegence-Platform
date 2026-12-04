"""
test_ingest: the Excel reader keeps mixed-type IDs as strings, and the parquet cache works.

Where it sits:  `uv run pytest` -> THIS -> ml.pipeline.ingest
Inputs:         a tiny Excel file written to pytest's tmp_path (real openpyxl round trip)
Outputs:        pass/fail
Concepts:       tmp_path fixture (isolated temp dir per test), monkeypatch (replace a function
                during a test), regression test for a bug we actually hit (parquet ArrowInvalid)
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from ml.pipeline import ingest


@pytest.fixture
def mixed_excel(tmp_path):
    """An Excel file whose InvoiceNo/StockCode columns mix numbers and text, like the UCI file."""
    df = pd.DataFrame(
        {
            "InvoiceNo": [536365, "C536379"],  # int and str in one column
            "StockCode": [71053, "85123A"],
            "Description": ["WHITE METAL LANTERN", None],
            "Quantity": [6, -1],
            "InvoiceDate": pd.to_datetime(["2010-12-01 08:26", "2010-12-01 09:41"]),
            "UnitPrice": [3.39, 27.5],
            "CustomerID": [17850.0, None],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    )
    path = tmp_path / "raw.xlsx"
    df.to_excel(path, index=False)
    return path


def test_ids_are_read_as_strings_and_parquet_can_store_them(mixed_excel, tmp_path):
    df = ingest.load_raw_data(mixed_excel)
    assert df["InvoiceNo"].tolist() == ["536365", "C536379"]  # "536365", not 536365 or "536365.0"
    assert df["StockCode"].tolist() == ["71053", "85123A"]
    # The original bug: this write raised ArrowInvalid when InvoiceNo mixed int and str.
    df.to_parquet(tmp_path / "out.parquet", index=False)


def test_missing_file_raises_with_download_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="UCI"):
        ingest.load_raw_data(tmp_path / "nope.xlsx")


def test_cache_is_used_when_fresh_and_rebuilt_when_stale(mixed_excel, tmp_path, monkeypatch):
    cache = tmp_path / "interim" / "raw.parquet"

    first = ingest.load_raw_cached(mixed_excel, cache)  # builds the cache
    assert cache.exists()

    # Fresh cache: Excel must NOT be read again. Make read_excel explode to prove it.
    def boom(*args, **kwargs):
        raise AssertionError("read_excel called although the cache is fresh")

    monkeypatch.setattr(ingest.pd, "read_excel", boom)
    second = ingest.load_raw_cached(mixed_excel, cache)
    pd.testing.assert_frame_equal(first, second)

    # Stale cache: make the Excel file newer than the cache -> it must be re-read (and boom).
    newer = cache.stat().st_mtime + 10
    os.utime(mixed_excel, (newer, newer))
    with pytest.raises(AssertionError, match="read_excel called"):
        ingest.load_raw_cached(mixed_excel, cache)
