"""
pipeline.categories: derive a product category from the free-text Description (D30).

Why this exists: the UCI Online Retail data has no category column, but the dashboard filters
and groups products by category. Rather than invent labels, we assign them with transparent
keyword rules that anyone can read, test and argue with.

Where it sits:  ml.scoring.batch (products table) -> categorize() -> data/predictions/products.parquet
                -> backend/app/data.py (Product.category) -> React products page filter
Inputs:         product descriptions such as "WHITE HANGING HEART T-LIGHT HOLDER"
Outputs:        one of CATEGORIES (or OTHER when no rule matches)
Concepts:       rule-based classification, first-match-wins priority ordering, whole-word regex
                matching (\b word boundaries), measuring coverage instead of assuming it

Rejected alternative: TF-IDF + K-Means on descriptions. Clusters form around colours and
patterns ("RED RETROSPOT ...") rather than product types, and still need hand naming.
"""

from __future__ import annotations

import re

import pandas as pd

OTHER = "Other"

# ORDER MATTERS: the first category whose pattern matches wins. Specific/seasonal intent goes
# first so "CHRISTMAS CANDLE" is Seasonal (why it sells) rather than Lighting (what it is),
# "CAKE CASES" (baking) is claimed by Kitchen before "CASES" can send it to Storage, and
# Toys runs before Stationery so "SNAP CARDS" / "CARD GAME" are toys, not greeting cards.
# Each entry is a list of words/phrases; matched as whole words, optional plural "S"/"ES".
RULES: list[tuple[str, list[str]]] = [
    ("Christmas & Seasonal", ["CHRISTMAS", "XMAS", "ADVENT", "SANTA", "REINDEER", "SNOWFLAKE", "NATIVITY",
                              "EASTER", "HALLOWEEN", "VALENTINE", "BAUBLE", "SNOWMAN", "ANGEL"]),
    ("Jewellery & Accessories", ["NECKLACE", "BRACELET", "EARRING", "RING", "BEAD", "DIAMANTE", "BROOCH",
                                 "PEARL", "HAIR", "PURSE", "UMBRELLA", "BLING", "SCARF", "WALLET",
                                 "HAND WARMER", "LIP GLOSS", "FAN", "MIRROR COMPACT"]),
    ("Lighting & Candles", ["T-LIGHT", "TLIGHT", "LIGHT", "CANDLE", "LANTERN", "LAMP", "INCENSE", "NIGHT LIGHT"]),
    ("Party & Celebrations", ["PARTY", "BIRTHDAY", "BUNTING", "BALLOON", "PARTY CONES", "PICNIC", "CONFETTI"]),
    ("Kitchen & Dining", ["MUG", "CUP", "SAUCER", "BOWL", "PLATE", "CUTLERY", "TEA", "TEAPOT", "COFFEE",
                          "CAKE", "BAKING", "KITCHEN", "PANTRY", "JUG", "DISH", "TRAY", "NAPKIN", "SPOON",
                          "CHOPSTICK", "LUNCH", "BOTTLE", "BISCUIT", "JAM", "APRON", "OVEN GLOVE", "TUMBLER",
                          "GLASS", "COASTER", "EGG CUP", "CAKESTAND", "BREAD", "RECIPE", "STRAW", "PLACEMAT", "POPCORN", "COOKIE", "CUTTER"]),
    ("Bags & Storage", ["BAG", "BOX", "TIN", "JAR", "BASKET", "CASE", "STORAGE", "HAMPER", "TRUNK", "CRATE",
                         "SHOPPER", "CONTAINER", "CHEST"]),
    ("Toys & Crafts", ["CHILDRENS", "CHILDREN", "TOY", "DOLLY", "DOLL", "SPACEBOY", "GAME", "PUZZLE", "JIGSAW",
                     "KIDS", "BABY", "PLAYHOUSE", "SKIPPING ROPE", "FELTCRAFT", "TEDDY", "DOMINOES",
                     "SPINNING TOP", "MAGIC", "WOODLAND ANIMAL", "CARD GAME", "SNAP CARDS", "PLAYING CARDS",
                     "PAINT SET", "COLOURING", "MODELLING", "KNITTING", "SEWING", "SKITTLES", "GLIDER", "CRAFT"]),
    ("Stationery & Gift Wrap", ["CARD", "WRAP", "NOTEBOOK", "PENCIL", "PEN", "STICKER", "TAPE", "RIBBON",
                                "ENVELOPE", "NOTEPAD", "JOURNAL", "ERASER", "RUBBER", "CRAYON", "CALENDAR",
                                "TISSUE", "GIFT TAG", "STATIONERY", "BOOKMARK"]),
    ("Garden & Outdoor", ["GARDEN", "PLANT", "PLANTER", "WATERING", "BIRD FEEDER", "BIRDHOUSE", "PARASOL",
                          "FLOWER POT", "HERB", "SEED", "TRELLIS", "WINDMILL",
                          "GARDENER", "KNEELING PAD"]),
    ("Home & Living", ["SIGN", "FRAME", "CLOCK", "MIRROR", "CUSHION", "DOORMAT", "WALL", "ART", "HOOK", "KNOB",
                    "DRAWER", "CABINET", "PHOTO", "GARLAND", "HANGER", "DECORATION", "ORNAMENT", "VASE",
                    "HOT WATER BOTTLE", "THROW", "BLANKET", "QUILT", "TOWEL", "DOOR", "SHELF", "STAND",
                    "HOLDER", "CHALKBOARD", "MAGNET", "WREATH", "BUTTERFLY", "HEART", "PLAQUE", "BELL",
                    "BUNNY", "CHICK", "FLOWER", "WICKER", "PAPER CHAIN", "WINDOW", "LETTERS", "BLOCK WORD",
                       "BLACK BOARD", "MEMOBOARD", "MEMO BOARD", "COAT RACK", "RACK", "PEG", "DOORSTOP"]),
]


def _compile(words: list[str]) -> re.Pattern:
    """One regex per category: whole-word match of any listed word/phrase, optional plural.
    \b stops "CARD" matching inside "CARDHOLDER"; (?:S|ES)? accepts "CARDS" and "BOXES".
    Longest phrases first so "HOT WATER BOTTLE" is tried before "BOTTLE"."""
    alts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")(?:S|ES)?\b")


_COMPILED = [(name, _compile(words)) for name, words in RULES]
CATEGORIES = [name for name, _ in RULES] + [OTHER]


def categorize(description: str | None) -> str:
    """Return the first category whose keywords appear in the description, else OTHER."""
    if not isinstance(description, str) or not description.strip():
        return OTHER
    text = description.upper()
    for name, pattern in _COMPILED:
        if pattern.search(text):
            return name
    return OTHER


def categorize_series(descriptions: pd.Series) -> pd.Series:
    """Vectorised-enough helper for a products table (3.8k rows: a plain map is fast)."""
    return descriptions.map(categorize).astype("str")


def coverage(products: pd.DataFrame, category_col: str = "category") -> dict:
    """How much of the catalog the rules explain: share of products and of revenue not OTHER.
    Reported in the batch log + decisions so 'uncategorized' never hides silently."""
    known = products[category_col] != OTHER
    return {"product_share": float(known.mean()),
            "revenue_share": float(products.loc[known, "revenue"].sum() / products["revenue"].sum())}
