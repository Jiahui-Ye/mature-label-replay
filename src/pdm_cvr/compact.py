from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_compact_metadata(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))


def load_compact_day(directory: Path, day: int) -> dict[str, np.ndarray]:
    with np.load(directory / f"day_{day:02d}.npz") as payload:
        return {name: payload[name] for name in payload.files}
