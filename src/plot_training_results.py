"""Plot training results from all reduction experiments saved in data/."""

import pickle
from pathlib import Path

from experiment_utils import plot_all_constraints_grid, plot_loss_grid

DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

for pkl_path in sorted(DATA_DIR.glob("**/*.pkl")):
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
