"""
viz: shared chart style and save helper for every report figure (M4 onward).

Where it sits:  ml/<model>/train.py, ml/evaluation/* -> THIS (apply_style, save) -> reports/figures/*.png
Inputs:         matplotlib figures
Outputs:        PNG files in reports/figures/
Concepts:       a consistent visual system (palette roles, recessive chrome), one color per
                single-series chart, grey for context, no dual axes, facets instead of >3 colors
                in scatter plots (same rules as notebook 03, see .claude/CLAUDE.md conventions)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: scripts save PNGs, never open windows
import matplotlib.pyplot as plt  # noqa: E402

# Reference data-viz palette, light mode. Use by ROLE:
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"  # text, secondary, chrome
BLUE = "#257de0"  # the series the chart is about
ORANGE = "#f47230"  # a second series to compare (max 3 series in one plot)
AQUA = "#00b894"  # third series
MUTED = "#bdbdbd"  # context: everything that is not the point
RED = "#ec4647"  # diverging pole opposite BLUE (polarity: e.g. raises vs lowers risk)

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def apply_style() -> None:
    """Recessive grid/axes, left-aligned bold titles, thin marks."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    })


def save(fig, name: str) -> Path:
    """Write reports/figures/<name>.png at 150 dpi and close the figure (frees memory)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
