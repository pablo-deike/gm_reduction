"""Create the data/ and figures/ subdirectories listed in dirs.json."""

import json
from pathlib import Path

root = Path(__file__).parent
manifest = json.loads((root / "dirs.json").read_text())

for subdir in manifest["experiments"].values():
    (root / "data" / subdir).mkdir(parents=True, exist_ok=True)
    (root / "figures" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  data/{subdir}/  figures/{subdir}/")

for subdir in manifest.get("figures_extra", []):
    (root / "figures" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  figures/{subdir}/")

for subdir in manifest.get("data_extra", []):
    (root / "data" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  data/{subdir}/")
