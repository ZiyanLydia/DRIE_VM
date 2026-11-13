"""
Per-cycle process features: for every live process signal, cycle and step (deposition, breakthrough, main
etch), the mean and the standard deviation of the 5 Hz samples in that step. 22 signals x 3 steps x 2 = 132 columns,
named '<signal>|<step>|mean' and '<signal>|<step>|std' with step in dep, bt, main.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STEPS = {"dep": "dep", "bt": "etch_bt", "main": "etch_main"}
TRIM = 1


def _trimmed(idx: np.ndarray, trim: int = TRIM) -> np.ndarray:
    if idx.size > 2 * trim:
        return idx[trim: idx.size - trim]
    return idx[idx.size // 2: idx.size // 2 + 1] if idx.size else idx


def per_cycle(trace: pd.DataFrame, cycles: pd.DataFrame, samples: pd.DataFrame, signals) -> pd.DataFrame:
    """One row per cycle (index = cycle number), the 2 x 3 x len(signals) step statistics."""
    X = trace[list(signals)].to_numpy(float); sub = samples.substep.to_numpy()
    names = [f"{c}|{b}|{s}" for b in STEPS for c in signals for s in ("mean", "std")]
    rows = []
    for cr in cycles.itertuples():
        a, e = int(cr.dep_start), int(cr.cycle_end); loc = np.arange(a, e); vals = []
        for label in STEPS.values():
            idx = _trimmed(loc[sub[a:e] == label])
            seg = X[idx] if idx.size else np.full((1, X.shape[1]), np.nan)
            vals.append(np.column_stack([seg.mean(0), seg.std(0)]).ravel())
        rows.append(np.concatenate(vals))
    return pd.DataFrame(rows, columns=names, index=pd.Index(cycles.cycle.to_numpy(), name="cycle"))
