"""
config: the project's shared constants: data window, prediction horizon, snapshot cutoffs, paths.

Where it sits:  imported by ml.features (and every model step) -> THIS (no imports from ml)
Inputs:         none (pure constants)
Outputs:        dates (pd.Timestamp), ints, Paths
Concepts:       single source of truth, rolling-origin evaluation, point-in-time snapshots
                (why these dates: .claude/decisions.md D4 and D18)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --- Data window --------------------------------------------------------------------------
DATA_START = pd.Timestamp("2010-12-01")  # first record 2010-12-01 08:26
DATA_END = pd.Timestamp("2011-12-10")  # EXCLUSIVE: last record 2011-12-09 12:50

# --- Prediction horizon (D4) ----------------------------------------------------------------
# Labels look at [T, T + 90 days). 86% of repeat-purchase gaps are <= 90 days (EDA section D).
HORIZON_DAYS = 90
HORIZON = pd.Timedelta(days=HORIZON_DAYS)

# --- Snapshot cutoffs (D4, D18) ----------------------------------------------------------------
# A monthly grid (every 30 days) that lands exactly on the validation and test cutoffs, because
# they are 90 days = 3 x 30 apart. The first cutoff leaves 44 days of history.
CUTOFF_STEP_DAYS = 30
FIRST_CUTOFF = pd.Timestamp("2011-01-14")
VAL_CUTOFF = pd.Timestamp("2011-06-13")
TEST_CUTOFF = pd.Timestamp("2011-09-11")  # its 90-day window ends exactly at DATA_END
SCORE_CUTOFF = DATA_END  # "today": features only, no labels yet (batch scoring for the UI)

GRID_CUTOFFS: tuple[pd.Timestamp, ...] = tuple(
    pd.date_range(FIRST_CUTOFF, TEST_CUTOFF, freq=f"{CUTOFF_STEP_DAYS}D")
)
ALL_CUTOFFS: tuple[pd.Timestamp, ...] = GRID_CUTOFFS + (SCORE_CUTOFF,)

# Fallback "typical gap" for one-time buyers when a snapshot has NO repeat customers at all
# (tiny test data only; real snapshots use the median gap of their own history, D19).
# 28 days = median gap from EDA section D.
FALLBACK_GAP_DAYS = 28.0

# --- Paths (relative to the repo root; run commands from there) --------------------------------
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")
SNAPSHOTS_PATH = FEATURES_DIR / "snapshots.parquet"

# Sanity checks at import time: if someone edits a date so the design breaks, fail immediately.
assert VAL_CUTOFF in GRID_CUTOFFS and TEST_CUTOFF in GRID_CUTOFFS, "val/test must be grid cutoffs"
assert TEST_CUTOFF + HORIZON == DATA_END, "test label window must end exactly at DATA_END"
