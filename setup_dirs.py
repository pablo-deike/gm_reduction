"""Create the data/ and figures/ subdirectories listed in dirs.json.

Experiment outputs live under a component-count prefix (``k{target}_to_k{reduced}``);
this materialises the tree for the default counts. Runs with other counts create
their directories on demand, so this only needs the defaults from ``src.run``.
"""

import json
from pathlib import Path

from src.run import DEFAULT_K_REDUCED, DEFAULT_K_TARGET

root = Path(__file__).parent
manifest = json.loads((root / "dirs.json").read_text())

k_prefix = f"k{DEFAULT_K_TARGET}_to_k{DEFAULT_K_REDUCED}"

for subdir in manifest["experiments"].values():
    (root / "data" / k_prefix / subdir).mkdir(parents=True, exist_ok=True)
    (root / "figures" / k_prefix / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  data/{k_prefix}/{subdir}/  figures/{k_prefix}/{subdir}/")

for subdir in manifest.get("figures_extra", []):
    (root / "figures" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  figures/{subdir}/")
