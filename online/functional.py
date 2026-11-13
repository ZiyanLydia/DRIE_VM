"""The functional embedding of Sayyed et al. 2026 (Proc. SPIE 13984, 139840C, their stage 1, sections 4.2 and
5.1), built without depth. Functional PCA: Ramsay & Silverman, Functional Data Analysis, Springer 2005.

Input: every cycle of every live process signal resampled to 30 points (data/features/cycle_signals.npz,
prep/signals.py). The cycles are split on the SF6 flow, as in their k-means phase separation (prep/cycles.py).

Their feature selection (4.2.4, the descriptors most correlated with depth) uses depth and is therefore not here; it
is applied in the scripts that compare with them (experiments/gpr_baseline.py, experiments/feature_compare.py).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TEMPORAL_MIN = 0.5
PHASE_REFERENCE = ("Gas5Flow",)
SHARE, MAX_COMPONENTS = 0.95, 6
DESCRIPTORS = ("mean", "sd", "p4", "p3", "p2", "p1", "p0")


def load_signals(cache, keys) -> tuple[np.ndarray, list]:
    """(wafers x cycles x signals x points in the order of `keys`, signal names)."""
    z = np.load(Path(cache) / "cycle_signals.npz"); order = {k: i for i, k in enumerate(z["keys"])}
    return z["X"][[order[k] for k in keys]].astype(float), [str(c) for c in z["channels"]]


def variance_split(X: np.ndarray, channels) -> pd.DataFrame:
    """Per signal, the shares of its variance (step 1 of the module docstring) over the wafers in X."""
    rows = []
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)   # cycles a run does not have are NaN
    for c, name in enumerate(channels):
        A = X[:, :, c, :]; tot = np.nanvar(A)
        if not tot > 0:
            rows.append(dict(signal=name, between_wafers=0.0, over_run=0.0, within_cycle=0.0, sample_noise=0.0)); continue
        wafer = np.nanmean(A, (1, 2), keepdims=True); cyc = np.nanmean(A, 2, keepdims=True)
        curve = np.nanmean(A - cyc, (0, 1), keepdims=True)
        rows.append(dict(signal=name, between_wafers=float(np.nanvar(np.broadcast_to(wafer, cyc.shape)[~np.isnan(cyc)]) / tot),
                         over_run=float(np.nanvar((cyc - wafer)[~np.isnan(cyc)]) / tot),
                         within_cycle=float(np.nanvar(np.broadcast_to(curve, A.shape)[~np.isnan(A)]) / tot),
                         sample_noise=float(np.nanvar(A - cyc - curve) / tot)))
    df = pd.DataFrame(rows); df["temporal"] = df.over_run + df.within_cycle
    df["kept"] = (df.temporal >= TEMPORAL_MIN) & ~df.signal.isin(PHASE_REFERENCE)
    return df


@dataclass
class FunctionalBasis:
    signals: list = field(default_factory=list)        # the kept signals, in file order
    index: list = field(default_factory=list)          # their positions in the signal file
    mean: list = field(default_factory=list)           # per kept signal: the mean cycle curve (30 points)
    components: list = field(default_factory=list)     # per kept signal: k x 30 principal curves
    explained: list = field(default_factory=list)      # per kept signal: share of variance of each component
    cleaning: pd.DataFrame | None = None               # the variance split of every signal


def fit(X: np.ndarray, channels) -> FunctionalBasis:
    """Cleaning and functional PCA on the training wafers' cycles X (wafers x cycles x signals x points)."""
    fb = FunctionalBasis(cleaning=variance_split(X, channels))
    for c, name in enumerate(channels):
        if not bool(fb.cleaning.kept.iat[c]):
            continue
        C = X[:, :, c, :].reshape(-1, X.shape[-1]); C = C[~np.isnan(C).any(1)]
        mu = C.mean(0); U, s, Vt = np.linalg.svd(C - mu, full_matrices=False)
        share = s ** 2 / np.sum(s ** 2); k = min(int(np.searchsorted(np.cumsum(share), SHARE) + 1), MAX_COMPONENTS)
        V = Vt[:k] * np.sign(Vt[:k, [np.argmax(np.abs(Vt[j])) for j in range(k)]].diagonal())[:, None]   # sign: the largest loading positive
        fb.signals.append(str(name)); fb.index.append(c); fb.mean.append(mu); fb.components.append(V); fb.explained.append(share[:k])
    return fb


def descriptors(X: np.ndarray, fb: FunctionalBasis) -> tuple[np.ndarray, list]:
    """Per wafer, 7 descriptors per component of every kept signal (step 3 of the module docstring)."""
    N, n_cyc = X.shape[:2]; cols, names = [], []
    for name, c, mu, V in zip(fb.signals, fb.index, fb.mean, fb.components):
        D = np.full((N, len(V) * len(DESCRIPTORS)), np.nan)
        for n in range(N):
            cyc = X[n, :, c, :]; ok = ~np.isnan(cyc).any(1); t = np.flatnonzero(ok) / max(n_cyc - 1, 1)
            S = (cyc[ok] - mu) @ V.T
            for j in range(len(V)):
                poly = np.polyfit(t, S[:, j], 4) if ok.sum() >= 6 else np.full(5, np.nan)
                D[n, j * 7:(j + 1) * 7] = np.r_[S[:, j].mean(), S[:, j].std(), poly]
        cols.append(D); names += [f"{name} | component {j + 1} | {d}" for j in range(len(V)) for d in DESCRIPTORS]
    return np.concatenate(cols, 1), names
