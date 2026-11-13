"""Every cycle of every live process signal on a common time grid, the input of the functional PCA (Sayyed et al.
2026, their section 4.2.2): the samples from the deposition start to the cycle end are linearly interpolated onto 30
equally spaced points. The last cycle of a run, cut when the plasma turns off, is left out (as in the per-cycle
features).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GRID = 30
MAX_CYCLES = 100


def resample(trace: pd.DataFrame, cycles: pd.DataFrame, signals) -> np.ndarray:
    """MAX_CYCLES x len(signals) x GRID, float32, NaN for cycles the run does not have."""
    X = trace[list(signals)].to_numpy(float); out = np.full((MAX_CYCLES, len(signals), GRID), np.nan, np.float32)
    t_dst = np.linspace(0, 1, GRID)
    for cr in cycles.iloc[:-1].itertuples():
        i = int(cr.cycle) - 1
        seg = X[int(cr.dep_start): int(cr.cycle_end)]
        if i >= MAX_CYCLES or len(seg) < 3:
            continue
        t_src = np.linspace(0, 1, len(seg))
        out[i] = np.stack([np.interp(t_dst, t_src, seg[:, j]) for j in range(seg.shape[1])])
    return out
