"""
The modules import each other by bare name (from features import ...),
so put this folder on the import path. That lets `uv run python -m src.<module>`
work from the project root without setting PYTHONPATH.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
