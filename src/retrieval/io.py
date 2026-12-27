"""JSON experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """Read a JSON artifact."""
    return json.loads(path.read_text())


def write_json(path: Path, result: Any) -> None:
    """Write a complete, human-readable JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
