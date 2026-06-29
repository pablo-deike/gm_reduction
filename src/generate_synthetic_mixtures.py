"""Generate the structured synthetic-mixture dataset from ``synthetic_config.json``.

Reads the JSON sweep manifest at the repo root, generates one structured original
mixture per grid point, and pickles the result to ``data/synthetic/<name>.pkl`` as
``{"mixtures": [SyntheticMixture.to_dict(), ...], "manifest": ...}``.

Run with::

    uv run python src/generate_synthetic_mixtures.py
"""

import json
import pickle
from pathlib import Path

from src.synthetic_mixtures import generate_dataset

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "synthetic_config.json"
DATA_DIR = ROOT / "data" / "synthetic"


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text())
    mixtures, manifest = generate_dataset(config)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{config['name']}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(
            {"mixtures": [m.to_dict() for m in mixtures], "manifest": manifest}, f
        )

    orders = config["order"]
    targets = config["target_orders"]
    ratios = sorted({n / l for n in orders for l in targets})
    print(f"Generated {len(mixtures)} mixtures -> {out_path}")
    print(f"  orders N: {orders}  targets L: {targets}")
    print(f"  N/L compression ratios: {ratios[0]:.1f}x .. {ratios[-1]:.1f}x")


if __name__ == "__main__":
    main()
