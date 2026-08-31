"""Matplotlib style matching the thesis LaTeX font (``\\usepackage{palatino}``).

Importing this module registers the bundled TeX Gyre Pagella fonts (the free,
metric-compatible successor to URW Palladio, which is what LaTeX's
``palatino`` package actually loads) with matplotlib's font manager and sets
them as the default text and math font for every plot in this repo.
"""

from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_FONT_DIR = (
    Path(__file__).resolve().parent.parent / "assets" / "fonts" / "tex-gyre-pagella"
)

for _font_file in sorted(_FONT_DIR.glob("*.otf")):
    fm.fontManager.addfont(str(_font_file))

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "TeX Gyre Pagella",
            "Palatino",
            "Palatino Linotype",
            "Book Antiqua",
            "serif",
        ],
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre Pagella",
        "mathtext.it": "TeX Gyre Pagella:italic",
        "mathtext.bf": "TeX Gyre Pagella:bold",
    }
)
