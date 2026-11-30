"""Generic plots for GM reductions — algorithm-agnostic.

Nothing here knows which algorithm produced a mixture. Every function takes plain
data — a target, a mapping of *label* to reduced mixture, a mapping of label to
number, a mapping of label to curve — so adding a reduction method never requires
touching this module.

Running and plotting are deliberately separate steps: the algorithms
(:mod:`src.reduction` for the classical ones, :mod:`src.training` for the gradient
ones) are called directly by the caller, and whatever they return is passed here as
plain dicts. ``notebooks/reduction_method_comparison.ipynb`` is the worked example.

It is also the single source of what the comparison figures call things --
:data:`LOSS_LABELS`, :func:`plot_comparison` and :func:`plot_slsqp_histories` -- so
every notebook that draws them names losses and lays out metric panels the same way.
Every text those figures draw is a keyword argument, its default the shared wording; a
``{name}`` in it is filled from the data (:func:`src.plot_style.fill`, which leaves
LaTeX braces alone), and ``method_labels`` renames methods without touching the data.

Contrast with ``utils.py``, which plots *averaged grids* over (dim x loss) for the
batch experiments, and with ``toy.py``, which plots a single reduction's training
evolution. This module plots several *finished* reductions against each other.
"""

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from gmtorch import GaussianMixture
from src.plot_style import fill, readable_log_axis  # also registers the thesis font
from src.toy import COMPONENTS_LABEL, REDUCED_LABEL, TARGET_LABEL, draw_density
from src.toy import plot_bounds as params_bounds
from src.training import extract_gm_params
from src.utils import METRIC_LABELS

DEFAULT_MAX_COLS = 3

#: How every figure names a loss, keyed by its short name in ``experiments.yaml``.
LOSS_LABELS: dict[str, str] = {
    "l2": r"$\mathcal{D}_{L_2}$",
    "cs": "CS",
    "nise": "NISE",
}

#: Fraction of a bar chart's height kept free above its tallest bar, for the value label.
LABEL_HEADROOM = 0.15
#: The narrowest value range a log bar chart spans, in decades, so values a few percent
#: apart are not stretched over the whole panel.
MIN_LOG_SPAN = 1.0
#: Width of one bar's slot in :func:`plot_comparison`, in inches: room for its value label.
BAR_SLOT = 0.65
#: A bar chart with more bars than this turns its value labels vertical, so that
#: neighbouring labels never overlap, and keeps :data:`VERTICAL_LABEL_HEADROOM` free.
MAX_FLAT_LABELS = 6
VERTICAL_LABEL_HEADROOM = 0.28
#: Dash patterns of :func:`plot_convergence`'s reference lines, in turn, so that two
#: methods that landed on the same value stay distinguishable.
REFERENCE_DASHES = ("--", ":", "-.", (0, (6, 2, 1, 2, 1, 2)))


def density_1d(gm: GaussianMixture, xs: torch.Tensor) -> np.ndarray:
    """Mixture pdf on a 1-D grid."""
    with torch.no_grad():
        return gm.prob(xs.unsqueeze(-1)).detach().cpu().numpy()


def plot_bounds(gm: GaussianMixture, pad: float = 3.0) -> list[tuple[float, float]]:
    """Per-dimension ``(min, max)`` covering the mixture's components with padding."""
    means = gm.means.detach()
    stds = gm.covariances.detach().diagonal(dim1=-2, dim2=-1).clamp(min=0).sqrt()
    lo = (means - pad * stds).min(dim=0).values
    hi = (means + pad * stds).max(dim=0).values
    return [(float(lo[d]), float(hi[d])) for d in range(gm.dim)]


def plot_densities(
    target: GaussianMixture,
    reduced: Mapping[str, GaussianMixture],
    *,
    subtitles: Mapping[str, str] | None = None,
    max_cols: int = DEFAULT_MAX_COLS,
    n_grid: int = 400,
    title: str = "",
    suptitle: str = "{title}",
    method_labels: Mapping[str, str] | None = None,
    target_label: str = TARGET_LABEL,
    reduced_label: str = REDUCED_LABEL,
    components_label: str = COMPONENTS_LABEL,
    xlabel: str | None = None,
    ylabel: str | None = None,
):
    """One panel per reduced mixture, each drawn against the same target.

    Parameters
    ----------
    target : GaussianMixture
        Drawn in every panel, so the panels are directly comparable.
    reduced : Mapping[str, GaussianMixture]
        Label to reduced mixture. Panel order follows the mapping's order.
    subtitles : Mapping[str, str], optional
        Extra text appended to a panel's title — a metric, a runtime, anything. Keyed
        like ``reduced``.
    max_cols : int
        Panels wrap onto further rows beyond this width.
    title, suptitle : str
        The figure title: ``suptitle`` filled with ``{title}``, ``{k_target}``,
        ``{k_reduced}`` and ``{dim}``; nothing is drawn when it comes out empty.
    method_labels : Mapping[str, str], optional
        Panel title of each label of ``reduced``; a label it lacks is its own title.
    target_label, reduced_label, components_label, xlabel, ylabel : str
        Legend entries and axis labels, as :func:`src.toy.draw_density` takes them.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if target.dim not in (1, 2):
        msg = f"plot_densities supports dim 1 or 2, got {target.dim}"
        raise ValueError(msg)

    n_cols = min(len(reduced), max_cols)
    n_rows = math.ceil(len(reduced) / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False
    )
    flat_axes = [ax for row in axes for ax in row]
    for unused in flat_axes[len(reduced) :]:
        unused.axis("off")

    target_params = extract_gm_params(target)
    bounds = params_bounds(target_params)
    for ax, (label, gm) in zip(flat_axes, reduced.items(), strict=False):
        draw_density(
            ax,
            target_params,
            extract_gm_params(gm),
            bounds,
            n_grid,
            target_label=target_label,
            reduced_label=reduced_label,
            components_label=components_label,
            xlabel=xlabel,
            ylabel=ylabel,
        )
        name = (method_labels or {}).get(label, label)
        ax.set_title(
            name if subtitles is None else f"{name}\n{subtitles.get(label, '')}"
        )

    heading = fill(
        suptitle,
        title=title,
        k_target=target.n_components,
        k_reduced=next(iter(reduced.values())).n_components,
        dim=target.dim,
    )
    if heading:
        fig.suptitle(heading)
    fig.tight_layout()
    return fig


def plot_slsqp_histories(  # noqa: PLR0913
    title: str,
    sub: pl.DataFrame,
    *,
    suptitle: str = "{title}, {loss} loss: N={k_target} → M={k_reduced}, d={dim}",
    divergence_title: str = "{loss} divergence",
    divergence_ylabel: str = "Divergence",
    nise_title: str = "NISE",
    nise_ylabel: str = "NISE",
    xlabel: str = "Step",
    loss_labels: Mapping[str, str] = LOSS_LABELS,
    method_labels: Mapping[str, str] | None = None,
) -> dict:
    """The divergence curves of every SLSQP row: the minimised divergence and NISE.

    Titled like the section's :func:`plot_comparison`, with the loss the run minimised; a
    classical merge has no trajectory. ``sub`` has the columns of
    :func:`src.utils.unified_experiments`. Returns the figures by loss.

    Every text takes ``{title}``, ``{loss}`` (through ``loss_labels``), ``{method}``
    (through ``method_labels``), ``{k_target}``, ``{k_reduced}`` and ``{dim}``.
    """
    figures = {}
    for row in sub.filter(pl.col("family") == "slsqp").iter_rows(named=True):
        fields = {
            "title": title,
            "loss": loss_labels.get(row["loss"], row["loss"]),
            "method": (method_labels or {}).get(row["method"], row["method"]),
            "k_target": row["k_target"],
            "k_reduced": row["k_reduced"],
            "dim": row["dim"],
        }
        fig, (ax_divergence, ax_nise) = plt.subplots(1, 2, figsize=(12, 4))
        ax_divergence.plot(row["divergence"])
        ax_divergence.set(
            title=fill(divergence_title, **fields),
            xlabel=fill(xlabel, **fields),
            ylabel=fill(divergence_ylabel, **fields),
            yscale="log",
        )
        ax_nise.plot(row["nise"])
        ax_nise.set(
            title=fill(nise_title, **fields),
            xlabel=fill(xlabel, **fields),
            ylabel=fill(nise_ylabel, **fields),
            yscale="log",
        )
        for ax in (ax_divergence, ax_nise):
            readable_log_axis(ax.yaxis)
        fig.suptitle(fill(suptitle, **fields))
        fig.tight_layout()
        figures[row["loss"]] = fig
    return figures


def bar_limits(
    values: Sequence[float], *, log: bool, headroom: float = LABEL_HEADROOM
) -> tuple[float, float]:
    """``(bottom, top)`` of a bar chart's value axis, with room for the value labels.

    The top leaves ``headroom`` of the axis height free above the tallest bar, measured
    on the axis's own scale -- on a log axis that is a fraction of the decades shown, so
    the label fits however many decades the bars span. A log axis spans at least
    :data:`MIN_LOG_SPAN` decades and starts a little below the smallest positive bar,
    which stays visible; a linear one starts at zero.
    """
    if log:
        positive = [value for value in values if value > 0]
        lo, hi = math.log10(min(positive)), math.log10(max(positive))
        bottom = lo - 0.15 * max(hi - lo, MIN_LOG_SPAN)
        top = (hi - headroom * bottom) / (1 - headroom)
        return 10**bottom, 10**top
    bottom = min(0.0, min(values))
    return bottom, (max(0.0, max(values)) - headroom * bottom) / (1 - headroom)


def plot_metric_bars(
    values: Mapping[str, float],
    *,
    ylabel: str,
    title: str = "",
    xlabel: str = "",
    value_format: str = "%.2e",
    log: bool = True,
    errors: Mapping[str, tuple[float, float]] | None = None,
    ax=None,
):
    """Bar chart of one number per method, sorted best (lowest) first.

    The methods are the tick labels; ``value_format`` is the ``%`` format of the value
    printed over each bar.

    ``log=True`` by default because reduction errors routinely span decades, and a
    linear axis then shows a single bar and a row of slivers. The value axis comes
    from :func:`bar_limits`, so every value label sits inside the axes; past
    :data:`MAX_FLAT_LABELS` bars the labels stand vertical. On a log axis a
    value of exactly ``0`` has no bar; it is labelled ``0`` at the bottom instead.

    ``errors``, if given, maps a method to the distances below and above its bar that
    a whisker spans (e.g. the range over several starts); a method it lacks has none.
    The value label sits above the whisker.
    """
    ordered = dict(sorted(values.items(), key=lambda item: item[1]))
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * len(ordered) + 2, 4))

    ax.bar(list(ordered), list(ordered.values()))
    spans = [(errors or {}).get(k, (0.0, 0.0)) for k in ordered]
    for index, (value, (below, above)) in enumerate(
        zip(ordered.values(), spans, strict=True)
    ):
        if below or above:
            ax.errorbar(
                index,
                value,
                yerr=[[below], [above]],
                fmt="none",
                ecolor="k",
                elinewidth=0.8,
                capsize=4,
            )
    tops = [value + above for value, (_, above) in zip(ordered.values(), spans)]
    bottoms = [value - below for value, (below, _) in zip(ordered.values(), spans)]
    vertical = len(ordered) > MAX_FLAT_LABELS
    if log:
        ax.set_yscale("log")
        readable_log_axis(ax.yaxis)
    if not log or any(value > 0 for value in ordered.values()):
        headroom = VERTICAL_LABEL_HEADROOM if vertical else LABEL_HEADROOM
        bottom, top = bar_limits([*bottoms, *tops], log=log, headroom=headroom)
        ax.set_ylim(bottom, top)
    labels = [
        "" if log and value <= 0 else value_format % value for value in ordered.values()
    ]
    for index, (label, top) in enumerate(zip(labels, tops, strict=True)):
        ax.annotate(
            label,
            (index, top),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90 if vertical else 0,
        )
    if log:
        for index, value in enumerate(ordered.values()):
            if value == 0:
                ax.annotate(
                    "0",
                    (index, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.figure.tight_layout()
    return ax.figure


def plot_comparison(
    title: str,
    dim: int,
    sub: pl.DataFrame,
    metrics: Mapping[str, str] = METRIC_LABELS,
    max_cols: int | None = None,
    *,
    suptitle: str = "{title}: N={k_target} → M={k_reduced}, d={dim}",
    metric_titles: Mapping[str, str] | None = None,
    xlabel: str = "",
    method_labels: Mapping[str, str] | None = None,
    value_format: str = "%.2e",
    errors: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
):
    """One bar chart per metric, over the methods of one experiment.

    ``sub`` has a ``method`` column, one column per key of ``metrics`` (default
    :data:`src.utils.METRIC_LABELS`) and ``k_target`` / ``k_reduced`` -- the columns of
    :func:`src.utils.unified_experiments`. A method that never recorded a metric is
    left out of that panel rather than drawn at zero, which is why the panels need not
    carry the same bars.

    A panel is at least 5 inches wide and :data:`BAR_SLOT` per bar beyond that, so the
    value labels never overlap; ``max_cols`` wraps the panels onto further rows.

    Text: ``metrics`` maps each column to its y-axis label and ``metric_titles`` to its
    panel title (none by default); ``method_labels`` renames the methods on the x axis;
    ``suptitle`` takes ``{title}``, ``{k_target}``, ``{k_reduced}`` and ``{dim}``.

    ``errors`` maps a metric to :func:`plot_metric_bars`' ``errors`` of its panel, keyed
    by the methods of ``sub``.
    """
    n_cols = min(len(metrics), max_cols or len(metrics))
    n_rows = math.ceil(len(metrics) / n_cols)
    width = max(5.0, BAR_SLOT * sub.height)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(width * n_cols, 4.5 * n_rows), squeeze=False
    )
    flat_axes = [ax for row in axes for ax in row]
    for unused in flat_axes[len(metrics) :]:
        unused.axis("off")
    for ax, (metric, ylabel) in zip(flat_axes, metrics.items(), strict=False):
        values = {
            (method_labels or {}).get(method, method): value
            for method, value in zip(sub["method"], sub[metric], strict=True)
            if value is not None
        }
        plot_metric_bars(
            values,
            ylabel=ylabel,
            title=(metric_titles or {}).get(metric, ""),
            xlabel=xlabel,
            value_format=value_format,
            log=True,
            errors={
                (method_labels or {}).get(method, method): span
                for method, span in (errors or {}).get(metric, {}).items()
            },
            ax=ax,
        )
    fig.suptitle(
        fill(
            suptitle,
            title=title,
            k_target=sub["k_target"][0],
            k_reduced=sub["k_reduced"][0],
            dim=dim,
        )
    )
    fig.tight_layout()
    return fig


def plot_convergence(
    histories: Mapping[str, Sequence[float]],
    *,
    references: Mapping[str, float] | None = None,
    xlabel: str = "iteration",
    ylabel: str = "$J_S$ (ISE)",
    title: str = "",
    log: bool = True,
    ax=None,
):
    """Iteration traces, optionally over horizontal reference lines.

    ``references`` draws one dashed horizontal line per entry — the natural way to
    show where a non-iterative method landed, so an iterative one can be read against
    it: the step at which a curve crosses a line is the step at which it overtakes
    that method. Each line takes its own dash pattern (:data:`REFERENCE_DASHES`), so
    two methods that landed on the same value both stay visible, and the legend sits
    outside the axes, never over a curve.

    Only pass curves whose x-axes mean the same thing; this function does not check.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    for label, history in histories.items():
        ax.plot(range(len(history)), history, label=label)

    for index, (label, value) in enumerate(sorted((references or {}).items())):
        ax.axhline(
            value,
            ls=REFERENCE_DASHES[index % len(REFERENCE_DASHES)],
            lw=1.2,
            color=f"C{index + len(histories)}",
            label=f"{label} (final)",
        )

    if log:
        ax.set_yscale("log")
        readable_log_axis(ax.yaxis)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    ax.figure.tight_layout()
    return ax.figure
