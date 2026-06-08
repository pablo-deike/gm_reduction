"""Plot training results from all reduction experiments saved in data/."""

import argparse
import pickle
from pathlib import Path

from experiment_utils import plot_all_constraints_grid, plot_loss_grid

DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "stems",
    nargs="*",
    metavar="STEM",
    help="stems of .pkl files to plot; if omitted, all are plotted",
)
args = parser.parse_args()
filter_stems = set(args.stems)

for pkl_path in sorted(DATA_DIR.glob("**/*.pkl")):
    if filter_stems and pkl_path.stem not in filter_stems:
        continue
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
    )
    print(f"Saved plots for: {stem} → {out_dir}")
