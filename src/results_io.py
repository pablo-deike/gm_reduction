"""Read/write experiment results as Parquet

One Parquet file per experiment, one row per ``(dim, loss_fn)`` — the curves and
params live in list/struct cells, mirroring the old ``results`` dict:

    stem | title | k_target | k_reduced | target_gen | init_gen | trainable | dim | loss_fn
        | divergence:            list[f64]                     # whole curve in one cell
        | normalized_divergence: list[f64]                     # dimensionless; NaN for jr2
        | mean_mahalanobis:      list[f64]                     # overall means, target-whitened
        | cov_riemannian:        list[f64]                     # overall covariances, geodesic
        | augmented_loss:        list[f64]
        | constraints:           list[struct{name, kind, values: list[f64]}]  # per-constraint curve + kind
        | target:                struct{weights, means, covariances}   # GM being reduced
        | inits:                 list[struct{weights, means, covariances}]  # step 0, as trained
        | cold_inits:            list[struct{weights, means, covariances}]  # step 0, pre-warm-start
        | finals:                list[struct{weights, means, covariances}]  # one per init

``target_gen``/``init_gen`` name the ``generators.yaml`` entries the target and the
reduced initialisations were drawn from, or are null for the historical
``GaussianMixture.random`` draw — so a saved run records how its data was made.
``warm_start`` names the ``warm_start.yaml`` entry that produced the starting
mixture, or is null. **When it is set, ``init_gen`` names the recorded cold
baseline, not what trained**: ``inits`` is always the mixture training began from,
and ``cold_inits`` holds the draw it replaced (empty when no warm start ran, and a
single entry when one did, since a warm start is deterministic).
``trainable`` records which reduced-GM parameters the run optimised (null = all
three), which is what separates a convex weights-only run from the full problem.
All three read back as ``None`` for files written before they existed, and
``normalized_divergence``, ``mean_mahalanobis`` and ``cov_riemannian`` read back
as empty lists for the same reason.

``mean_mahalanobis`` and ``cov_riemannian`` are the standardized moment distances
of :mod:`src.moments` — reported, never optimised.

Per-constraint data is a *list* of structs (not a struct keyed by name) so an
experiment with no constraints serialises fine — an empty list is valid Parquet,
an empty struct is not. ``means`` is a list (length dim) and ``covariances`` a
nested list (dim x dim); ``weights`` a list (length n_components).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.training import TrainingHistory

SUFFIX = ".parquet"


def save_results(
    data_dir: Path,
    stem: str,
    *,
    results: dict[tuple[int, str], TrainingHistory],
    title: str,
    k_target: int,
    k_reduced: int,
    constraint_kinds: dict[str, str],
    target_gen: str | None = None,
    init_gen: str | None = None,
    warm_start: str | None = None,
    trainable: list[str] | None = None,
) -> Path:
    """Write one row per ``(dim, loss_fn)`` to ``<stem>.parquet``. Returns the path."""
    rows = [
        {
            "stem": stem,
            "title": title,
            "k_target": k_target,
            "k_reduced": k_reduced,
            "target_gen": target_gen,
            "init_gen": init_gen,
            "warm_start": warm_start,
            "trainable": trainable,
            "dim": dim,
            "loss_fn": loss_fn,
            "divergence": h.divergence,
            "normalized_divergence": h.normalized_divergence,
            "mean_mahalanobis": h.mean_mahalanobis,
            "cov_riemannian": h.cov_riemannian,
            "augmented_loss": h.augmented_loss,
            "constraints": [
                {"name": name, "kind": constraint_kinds.get(name), "values": values}
                for name, values in h.constraint_violations.items()
            ],
            "target": h.target_params,
            "inits": h.all_init_params,
            "cold_inits": h.all_cold_init_params,
            "finals": h.all_final_params,
        }
        for (dim, loss_fn), h in results.items()
    ]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{stem}{SUFFIX}"
    pl.DataFrame(rows).write_parquet(path)
    return path


def load_results(path: Path) -> dict:
    """Reconstruct the bundle from ``<stem>.parquet``.

    Returns ``results`` (``(dim, loss_fn) -> TrainingHistory``) plus ``dims``,
    ``loss_fns`` (names, in original order), ``title``, ``k_target``, ``k_reduced``,
    ``stem``, ``constraint_kinds`` and the ``target_gen``/``init_gen``/``warm_start`` names —
    everything the plot and moment readers need. The generator names come back as
    ``None`` for files written before they were recorded.
    """
    df = pl.read_parquet(path)
    rows = list(df.iter_rows(named=True))  # structs -> dicts, lists -> lists

    results = {
        (r["dim"], r["loss_fn"]): TrainingHistory(
            divergence=r["divergence"],
            normalized_divergence=r.get("normalized_divergence") or [],
            mean_mahalanobis=r.get("mean_mahalanobis") or [],
            cov_riemannian=r.get("cov_riemannian") or [],
            augmented_loss=r["augmented_loss"],
            constraint_violations={c["name"]: c["values"] for c in r["constraints"]},
            all_final_params=r["finals"],
            all_init_params=r.get("inits") or [],
            all_cold_init_params=r.get("cold_inits") or [],
            target_params=r["target"],
        )
        for r in rows
    }
    first = rows[0]
    return {
        "results": results,
        "dims": sorted({r["dim"] for r in rows}),
        "loss_fns": list(dict.fromkeys(r["loss_fn"] for r in rows)),  # keep order
        "title": first["title"],
        "k_target": first["k_target"],
        "k_reduced": first.get("k_reduced", first.get("k_pred")),
        "stem": first["stem"],
        "target_gen": first.get("target_gen"),
        "init_gen": first.get("init_gen"),
        "warm_start": first.get("warm_start"),
        "trainable": first.get("trainable"),
        "constraint_kinds": {c["name"]: c["kind"] for c in first["constraints"]},
    }
