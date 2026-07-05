"""One-time migration: convert experiment-result pickles to parquet.

Writes ``<stem>.parquet`` next to each ``<stem>.pkl`` result bundle (via
``src.results_io.save_results``). Non-bundle pickles (e.g. synthetic data) are
skipped. Run ``src.validate_parquet`` afterwards to confirm the translation,
then delete the pickles.

    uv run python -m src.convert_pickles
"""

import pickle
import re
from pathlib import Path

from src.results_io import save_results
from src.run import DEFAULT_K_PRED, DEFAULT_K_TARGET

DATA_DIR = Path(__file__).parent.parent / "data"

# Old pickles stored the full title; new bundles store the descriptive part only
# (the plot composes the "$K=a \to K=b$:" prefix). Strip it so both are consistent.
_TITLE_PREFIX = re.compile(r"^GM Reduction \$K=\d+ \\to K=\d+\$: ")


def _is_bundle(obj) -> bool:
    return isinstance(obj, dict) and "results" in obj and "stem" in obj


def convert(pkl_path: Path) -> Path | None:
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    if not _is_bundle(d):
        print(f"  skip (not a result bundle): {pkl_path.relative_to(DATA_DIR)}")
        return None
    out = save_results(
        pkl_path.parent,
        d["stem"],
        results=d["results"],
        title=_TITLE_PREFIX.sub("", d["title"]),
        k_target=d.get("k_target", DEFAULT_K_TARGET),
        k_pred=d.get("k_pred", DEFAULT_K_PRED),
        constraint_kinds=d.get("constraint_kinds") or {},
    )
    print(f"  converted: {pkl_path.name} -> {out.name}")
    return out


def main() -> None:
    for pkl_path in sorted(DATA_DIR.glob("**/*.pkl")):
        try:
            convert(pkl_path)
        except Exception as e:  # noqa: BLE001 - report and continue the batch
            print(f"  FAILED {pkl_path.relative_to(DATA_DIR)}: {e}")


if __name__ == "__main__":
    main()
