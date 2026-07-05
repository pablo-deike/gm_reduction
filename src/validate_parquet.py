"""Validate the pickle -> parquet translation field by field.

For every result-bundle pickle under ``data/``, load both the pickle and its
``<stem>.parquet`` and assert they carry the same data: metadata, every loss /
violation curve, and every target/final GM parameter (within a tiny float
tolerance). Prints a per-file PASS/FAIL report and exits non-zero on any
mismatch, so it is safe to run before deleting the pickles.

    uv run python -m src.validate_parquet
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np

from src.results_io import SUFFIX, load_results
from src.run import DEFAULT_K_PRED, DEFAULT_K_TARGET

DATA_DIR = Path(__file__).parent.parent / "data"
ATOL = 1e-9

# Conversion normalises the title to its descriptive part; strip the prefix from
# the pickle side too so the comparison reflects that intentional transform.
_TITLE_PREFIX = re.compile(r"^GM Reduction \$K=\d+ \\to K=\d+\$: ")


def _close(a, b) -> bool:
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=ATOL)


def _params_equal(a: dict | None, b: dict | None) -> bool:
    if a is None or b is None:
        return a is b
    return all(_close(a[k], b[k]) for k in ("weights", "means", "covariances"))


def validate(pkl_path: Path) -> list[str] | None:
    """Return a list of mismatch messages, [] if identical, or None if skipped."""
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    if not (isinstance(d, dict) and "results" in d and "stem" in d):
        return None

    parquet = pkl_path.with_suffix(SUFFIX)
    if not parquet.exists():
        return [f"no parquet found at {parquet.name}"]
    q = load_results(parquet)

    errs: list[str] = []
    if _TITLE_PREFIX.sub("", d["title"]) != q["title"]:
        errs.append("title")
    if d.get("k_target", DEFAULT_K_TARGET) != q["k_target"]:
        errs.append("k_target")
    if d.get("k_pred", DEFAULT_K_PRED) != q["k_pred"]:
        errs.append("k_pred")
    # Only validate kinds when the source pickle actually recorded them; older
    # bundles have constraint_kinds=None, faithfully stored as null kinds.
    pkl_kinds = d.get("constraint_kinds")
    if pkl_kinds and pkl_kinds != q["constraint_kinds"]:
        errs.append("constraint_kinds")
    if set(d["results"]) != set(q["results"]):
        errs.append("result keys")
        return errs  # can't compare per-key further

    for key, hp in d["results"].items():
        hq = q["results"][key]
        if not _close(hp.divergence, hq.divergence):
            errs.append(f"{key} divergence")
        if not _close(hp.augmented_loss, hq.augmented_loss):
            errs.append(f"{key} augmented_loss")
        if set(hp.constraint_violations) != set(hq.constraint_violations):
            errs.append(f"{key} violation names")
        else:
            for name, series in hp.constraint_violations.items():
                if not _close(series, hq.constraint_violations[name]):
                    errs.append(f"{key} violation:{name}")
        if not _params_equal(hp.target_params, hq.target_params):
            errs.append(f"{key} target_params")
        if len(hp.all_final_params) != len(hq.all_final_params):
            errs.append(f"{key} n_final_params")
        else:
            for i, (pp, pq) in enumerate(
                zip(hp.all_final_params, hq.all_final_params)
            ):
                if not _params_equal(pp, pq):
                    errs.append(f"{key} final_params[{i}]")
    return errs


def main() -> None:
    any_fail = False
    checked = 0
    for pkl_path in sorted(DATA_DIR.glob("**/*.pkl")):
        errs = validate(pkl_path)
        if errs is None:
            continue
        checked += 1
        rel = pkl_path.relative_to(DATA_DIR)
        if errs:
            any_fail = True
            print(f"FAIL  {rel}")
            for e in errs:
                print(f"        - {e}")
        else:
            print(f"PASS  {rel}")
    print(f"\n{checked} bundle(s) checked; {'SOME FAILED' if any_fail else 'all identical'}.")
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
