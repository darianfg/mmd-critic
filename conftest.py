"""Make the project root importable for tests before the package is installed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
