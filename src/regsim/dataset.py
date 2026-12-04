"""Compose a full simulated dataset from a config and a seed; save / load it as a directory."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import pose_from_config
from .observe import observe_exvivo, observe_invivo_planes, observe_invivo_stack
from .tissue import simulate_tissue

TABLES = ('cells', 'invivo_planes', 'invivo_reporter', 'invivo_stack', 'exvivo')


def simulate_dataset(cfg, seed) -> dict:
    """Independent random streams per component, so changing e.g. the deformation leaves the tissue unchanged."""
    # appending keys keeps earlier streams unchanged (SeedSequence children are indexed)
    keys = ('tissue', 'planes', 'stack', 'cut', 'smooth', 'vessel', 'noise', 'reporter')
    rng = {k: np.random.default_rng(s) for k, s in zip(keys, np.random.SeedSequence(seed).spawn(len(keys)))}
    pose = pose_from_config(cfg)
    cells = simulate_tissue(rng['tissue'], cfg)
    return dict(
        cells=cells,
        invivo_planes=observe_invivo_planes(rng['planes'], cells, cfg),
        invivo_reporter=observe_invivo_planes(rng['reporter'], cells, cfg, marker='reporter'),
        invivo_stack=observe_invivo_stack(rng['stack'], cells, cfg),
        exvivo=observe_exvivo(rng, cells, cfg, pose),
        meta=dict(seed=int(seed), config=cfg, pose={k: np.asarray(v).tolist() for k, v in pose.items()}),
    )


def pose_from_meta(meta) -> dict:
    return {k: np.asarray(v) for k, v in meta['pose'].items()}


def save_dataset(ds, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        ds[t].to_csv(out_dir / f'{t}.csv', index=False)
    (out_dir / 'meta.json').write_text(json.dumps(ds['meta'], indent=2))


def load_dataset(in_dir) -> dict:
    in_dir = Path(in_dir)
    ds = {t: pd.read_csv(in_dir / f'{t}.csv') for t in TABLES}
    ds['meta'] = json.loads((in_dir / 'meta.json').read_text())
    return ds
