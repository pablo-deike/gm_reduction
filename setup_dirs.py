"""Create the data/ and figures/ subdirectories listed in dirs.json."""

import json
from pathlib import Path

root = Path(__file__).parent
manifest = json.loads((root / "dirs.json").read_text())

for subdir in manifest.get("data", []):
    (root / "data" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  data/{subdir}/")

for subdir in manifest.get("figures", []):
    (root / "figures" / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  figures/{subdir}/")
