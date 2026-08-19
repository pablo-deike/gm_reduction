from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from src import plot_style  # noqa: F401  (registers the thesis font on import)

DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
PARQUET_PATH = DATA_DIR / "constraint_search_results.parquet"

df = pl.read_parquet(PARQUET_PATH)

dims = sorted(df["dim"].unique().to_list())
loss_fns = sorted(df["loss_fn"].unique().to_list())
combo_codes = sorted(df["combo_code"].unique().to_list())

for combo_code in combo_codes:
    combo_df = df.filter(pl.col("combo_code") == combo_code)
    combo_label = combo_df["combo_label"][0]

    for metric, col, out_dir in [
        (
            "Divergence",
            "pure_loss_mean",
            FIGURES_DIR / "constraint_search" / "divergence",
        ),
        (
            "Augmented Loss",
            "aug_loss_mean",
            FIGURES_DIR / "constraint_search" / "augmented_loss",
        ),
    ]:
        fig, axes = plt.subplots(len(dims), len(loss_fns), figsize=(15, 12))
        fig.suptitle(
            f"{metric} — {combo_label}  [{combo_code}] for reduction from 5 to 2 components",
            fontsize=13,
        )

        for row, dim in enumerate(dims):
            for col_idx, loss_fn in enumerate(loss_fns):
                ax = axes[row, col_idx]
                cell_df = combo_df.filter(
                    (pl.col("dim") == dim) & (pl.col("loss_fn") == loss_fn)
                ).sort("step")

                ax.plot(cell_df["step"].to_list(), cell_df[col].to_list())
                ax.set_title(f"{loss_fn} (dim={dim})")
                ax.set_xlabel("step")
                ax.set_ylabel("loss")

        plt.tight_layout()
        filename = out_dir / f"constraint_search_{combo_code}.png"
        plt.savefig(filename, dpi=150)
        plt.close()
