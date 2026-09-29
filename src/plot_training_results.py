"""Plot training results from all reduction experiments saved in data/."""

import argparse
from pathlib import Path

from src.results_io import SUFFIX, load_results
from src.utils import (
    plot_all_constraints_grid,
    plot_loss_grid,
    plot_moment_distance_grid,
)

DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "subdirs",
    nargs="*",
    metavar="SUBDIR",
    help="subpaths under data/ to plot (e.g. 'augmented_lagrangian') or a file stem (e.g. 'reduction_hard_moments'); matched against any contiguous segment of the file's directory path or its stem; if omitted, all are plotted",
)
parser.add_argument(
    "--ignore-errors",
    action="store_true",
    help="skip files that fail to load or plot instead of crashing",
)
args = parser.parse_args()
filter_subdirs = [Path(s).parts for s in args.subdirs]


def _matches(result_path: Path) -> bool:
    rel_parts = result_path.parent.relative_to(DATA_DIR).parts
    stem = result_path.name[: -len(SUFFIX)]
    return any(
        stem == f[-1]
        or any(
            rel_parts[i : i + len(f)] == f for i in range(len(rel_parts) - len(f) + 1)
        )
        for f in filter_subdirs
    )


# Experiment bundles live under the component-count prefix (k{target}_to_k{reduced}/);
# globbing there avoids picking up other parquet files (e.g. constraint_search).
for result_path in sorted(DATA_DIR.glob(f"k*_to_k*/**/*{SUFFIX}")):
    if filter_subdirs and not _matches(result_path):
        continue
    try:
        run = load_results(result_path)

        stem = run["stem"]
        # The parquet stores the descriptive title plus the component counts; the
        # "$K=a \to K=b$:" prefix is composed here so it matches the run that
        # produced the data.
        title = run["title"]
        k_target, k_reduced = run.get("k_target"), run.get("k_reduced")
        if k_target is not None and k_reduced is not None:
            title = rf"GM Reduction $K={k_target} \to K={k_reduced}$: {title}"

        out_dir = FIGURES_DIR / result_path.parent.relative_to(DATA_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        plot_loss_grid(
            run["results"],
            run["dims"],
            run["loss_fns"],
            title=title,
            output_path=str(out_dir / f"{stem}_loss.png"),
        )
        plot_moment_distance_grid(
            run["results"],
            run["dims"],
            run["loss_fns"],
            title=title,
            output_path=str(out_dir / f"{stem}_moments.png"),
        )
        plot_all_constraints_grid(
            run["results"],
            run["dims"],
            run["loss_fns"],
            title_prefix=title,
            output_prefix=str(out_dir / stem),
            constraint_kinds=run.get("constraint_kinds"),
        )
        print(f"Saved plots for: {stem} → {out_dir}")
    except Exception as e:
        if args.ignore_errors:
            print(f"Skipping {result_path.name}: {e}")
            continue
        raise
