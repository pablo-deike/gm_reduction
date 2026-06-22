"""Plot training results from all reduction experiments saved in data/."""

import argparse
import pickle
from pathlib import Path

from src.experiment_utils import plot_all_constraints_grid, plot_loss_grid

DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "subdirs",
    nargs="*",
    metavar="SUBDIR",
    help="subpaths under data/ to plot (e.g. 'deep_training/l2') or a file stem (e.g. 'reduction_hard_moments'); matched against any contiguous segment of the file's directory path or its stem; if omitted, all are plotted",
)
parser.add_argument(
    "--ignore-errors",
    action="store_true",
    help="skip files that fail to load or plot instead of crashing",
)
args = parser.parse_args()
filter_subdirs = [Path(s).parts for s in args.subdirs]


def _matches(pkl_path: Path) -> bool:
    rel_parts = pkl_path.parent.relative_to(DATA_DIR).parts
    return any(
        pkl_path.stem == f[-1]
        or any(
            rel_parts[i : i + len(f)] == f
            for i in range(len(rel_parts) - len(f) + 1)
        )
        for f in filter_subdirs
    )


for pkl_path in sorted(DATA_DIR.glob("**/*.pkl")):
    if filter_subdirs and not _matches(pkl_path):
        continue
    try:
        with open(pkl_path, "rb") as f:
            run = pickle.load(f)

        stem = run["stem"]
        title = run["title"]
        out_dir = FIGURES_DIR / pkl_path.parent.relative_to(DATA_DIR)

        plot_loss_grid(
            run["results"],
            run["dims"],
            run["loss_fns"],
            title=title,
            output_path=str(out_dir / f"{stem}_loss.png"),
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
            print(f"Skipping {pkl_path.name}: {e}")
            continue
        raise
