"""Read only from the supplied study extract. Write to a separate run directory."""

import os
from pathlib import Path

INPUT = Path(os.environ["HBN_TABLES"])
OUTPUT = Path(os.environ["HBN_OUTPUT"])
