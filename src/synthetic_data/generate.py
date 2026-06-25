"""Read the synthetic-data manifest, run the generators, and pickle the results.

Run with::

    uv run python src/synthetic_data/generate.py

Writes one pickle per generator kind into ``data/synthetic/``:
``{"samples": [s.to_dict() for s in samples], "manifest": <entry>, "kind": ...}``.
"""

import json
import pickle
from pathlib import Path

from src.synthetic_data.digital_twin import simulate_twin_step
from src.synthetic_data.structured_sampler import (
    generate_structured_grid,
    sample_structured_mixture,
)

ROOT = Path(__file__).parent.parent.parent


def _save(name: str, payload: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved: {path}  ({len(payload['samples'])} samples)")


def main() -> None:
    manifest = json.loads((ROOT / "synthetic_manifest.json").read_text())
    subdir = json.loads((ROOT / "dirs.json").read_text())["experiments"]["synthetic"]
    out_dir = ROOT / "data" / subdir

    structured = manifest["structured"]
    structured_samples = generate_structured_grid(structured)
    _save(
        structured["name"],
        {
            "samples": [s.to_dict() for s in structured_samples],
            "manifest": structured,
            "kind": "structured",
        },
        out_dir,
    )

    twin = manifest["twin"]
    prior = sample_structured_mixture(**twin["prior"])
    twin_sample = simulate_twin_step(
        prior_gm=prior.gm,
        regimes=twin["regimes"],
        obs_var=twin["measurement"]["obs_var"],
        true_regime=twin["measurement"]["true_regime"],
        seed=twin["seed"],
    )
    _save(
        twin["name"],
        {
            "samples": [twin_sample.to_dict()],
            "manifest": twin,
            "kind": "twin",
        },
        out_dir,
    )


if __name__ == "__main__":
    main()
