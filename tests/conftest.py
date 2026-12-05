import sys
from pathlib import Path

# make `progot` importable when running `pytest tests` from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
