"""
test_categories: keyword rules that give products a category (D30).

Where it sits:  `uv run pytest` -> THIS -> ml.pipeline.categories
Concepts:       rule-based classification, first-match-wins priority, whole-word regex matching
"""

from __future__ import annotations

import pandas as pd
import pytest

from ml.pipeline.categories import CATEGORIES, OTHER, categorize, coverage


@pytest.mark.parametrize("description, expected", [
    ("WHITE HANGING HEART T-LIGHT HOLDER", "Lighting & Candles"),   # T-LIGHT beats HOLDER/HEART (priority)
    ("JUMBO BAG RED RETROSPOT", "Bags & Storage"),
    ("PACK OF 72 RETROSPOT CAKE CASES", "Kitchen & Dining"),       # CAKE (Kitchen) before CASES (Storage)
    ("PAPER CHAIN KIT 50'S CHRISTMAS", "Christmas & Seasonal"),     # seasonal intent wins
    ("VINTAGE SNAP CARDS", "Toys & Crafts"),                        # a card GAME, not greeting cards
    ("GREETING CARD", "Stationery & Gift Wrap"),
    ("PARTY BUNTING", "Party & Celebrations"),
    ("EDWARDIAN PARASOL NATURAL", "Garden & Outdoor"),
    ("DOORMAT KEEP CALM AND COME IN", "Home & Living"),
    ("HAND WARMER OWL DESIGN", "Jewellery & Accessories"),
])
def test_known_products(description, expected):
    assert categorize(description) == expected


def test_whole_words_only():
    # "CARD" must not fire inside "CARDHOLDER"-style tokens, nor "TIN" inside "PAINTING".
    assert categorize("ABSTRACT PAINTING") == OTHER
    assert categorize("CARDBOARD XYZ") == OTHER


def test_plurals_and_missing_text():
    assert categorize("SET OF 3 MUGS") == "Kitchen & Dining"
    assert categorize("ASSORTED BOXES") == "Bags & Storage"
    assert categorize(None) == OTHER and categorize("  ") == OTHER


def test_coverage_counts_products_and_revenue():
    df = pd.DataFrame({"category": ["Kitchen & Dining", OTHER], "revenue": [90.0, 10.0]})
    assert coverage(df) == {"product_share": 0.5, "revenue_share": 0.9}
    assert CATEGORIES[-1] == OTHER and len(set(CATEGORIES)) == len(CATEGORIES)
