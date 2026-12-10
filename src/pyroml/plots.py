"""Shared matplotlib style (validated categorical palette, recessive axes)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: Product colours: first three slots of the reference categorical palette
#: (validated colour-blind safe for all pairs on a light surface).
PRODUCT_COLORS: dict[str, str] = {"oil": "#257de0", "gas": "#f47230", "solid": "#00b894"}
SERIES: list[str] = ["#257de0", "#f47230", "#00b894"]
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def apply_style() -> None:
    """Global rcParams: thin marks, light grid, no top/right spines."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def caption(fig, text: str, y: float = -0.1) -> None:
    """Small caveat line under the figure (y in figure coordinates, below the axes labels)."""
    fig.text(0.0, y, text, ha="left", va="top", fontsize=7.5, color=TEXT2, wrap=True)
