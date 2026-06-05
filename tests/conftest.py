"""Pytest configuration: make the project's ``src/`` importable.

Scripts in ``src/`` use bare imports (``from training import ...``) and are run
from the ``src/`` directory. Tests run from the repo root, so we put ``src/`` on
``sys.path`` here to import the same modules the experiment scripts use.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
