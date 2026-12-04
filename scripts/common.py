"""Shared utilities for scripts. Keep this small; move stable code into src/regsim/."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / 'local_data' / 'res'
FIG_DIR = REPO / 'local_data' / 'fig'


def write_json(obj, path):
    """JSON with numpy scalars/arrays converted."""
    def conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Not JSON serializable: {type(o)}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv))
