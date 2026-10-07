"""Matplotlib style matching the thesis LaTeX font (``\\usepackage{palatino}``).

Importing this module registers the bundled TeX Gyre Pagella fonts (the free,
metric-compatible successor to URW Palladio, which is what LaTeX's
``palatino`` package actually loads) with matplotlib's font manager and sets
them as the default text and math font for every plot in this repo. ``\\mathcal``
takes matplotlib's bundled ``cmsy10``, the Computer Modern calligraphic alphabet that
LaTeX's ``\\mathcal`` uses under ``palatino`` too.

:func:`readable_log_axis` is the one tick rule every log axis follows, and :func:`fill`
the one placeholder rule of every figure text.
"""

import math
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.axis import Axis
from matplotlib.ticker import LogFormatterSciNotation

# The minor ticks a log axis labels, by the decades it spans: the first entry whose span
# is not exceeded applies, and a wider axis labels its decades alone. ``None`` labels
# every minor tick below a mantissa of 9, whose label would touch the next decade's.
MINOR_LABELS: tuple[tuple[float, frozenset[int] | None], ...] = (
    (0.5, None),
    (1.0, frozenset({2, 3, 5})),
    (2.0, frozenset({2, 5})),
)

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
        "mathtext.cal": "cmsy10",
    }
)


class _ReadableLogFormatter(LogFormatterSciNotation):
    """Minor-tick labels for a log axis, as many as its span leaves room for (:data:`MINOR_LABELS`)."""

    def __init__(self) -> None:
        super().__init__(labelOnlyBase=False, minor_thresholds=(math.inf, math.inf))

    def __call__(self, x, pos=None):
        low, high = sorted(self.axis.get_view_interval())
        decades = math.log10(high / low)
        mantissa = x / 10 ** math.floor(math.log10(x) + 1e-9)
        for span, labels in MINOR_LABELS:
            if decades <= span:
                whole = round(mantissa)
                shown = (
                    mantissa < 9 - 1e-6
                    if labels is None
                    else whole in labels and math.isclose(mantissa, whole)
                )
                return super().__call__(x, pos) if shown else ""
        return ""


def readable_log_axis(axis: Axis) -> None:
    """Label the minor ticks of a log ``axis`` that spans too few decades to read.

    Matplotlib labels only the decades of a log axis once it spans more than one, so a
    curve over a decade or two can be left with a single labelled tick, or none. Call
    it after the scale is set: ``set_yscale("log")`` resets the formatter.
    """
    axis.set_minor_formatter(_ReadableLogFormatter())


def fill(template: str, **fields) -> str:
    r"""``template`` with each ``{name}`` of ``fields`` replaced by its value.

    Only the named placeholders are touched, so any other brace -- LaTeX such as
    ``$\mathcal{D}_{L_2}$`` -- passes through as written, where ``str.format`` would need
    it doubled. Format a number before passing it: no format spec is read.
    """
    for name, value in fields.items():
        template = template.replace(f"{{{name}}}", str(value))
    return template
