"""Optical-emission features per cycle and step: 15 quantities x 3 steps = 45 columns named 'oes|<quantity>|<step>'."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import raw
from .cycles import segment

F_LINES = (623.965, 634.851, 641.366, 677.397, 685.603, 690.248, 703.747, 712.789, 720.237, 739.869, 775.470)  # NIST F I, air
F_MAIN = 685.603
RAW_SHIFT = -1.2                   # nm: the stored axis against the true one, before the correction
EDGE_S = 0.25
STEPS = ("dep", "bt", "main")
USABLE = (390.0, 884.0)            # no emission above the noise below about 390 nm
WINDOWS = {
    "F685": ("685.15-686.05", "684.06-684.91;686.30-686.40;687.80-688.08"),
    "F703": ("703.30-704.20", "701.22-703.00;704.39-706.16"),
    "F_sum": ("623.51-624.41;634.40-635.30;640.92-641.82;685.15-686.05;689.80-690.70;703.30-704.20;712.34-713.24;739.42-740.32;775.02-775.92",
              "621.48-623.28;624.69-626.49;632.43-634.23;635.64-637.25;638.84-640.64;642.05-643.84;684.06-684.91;686.30-686.40;687.80-688.08;"
              "687.80-689.58;691.72-692.75;701.22-703.00;704.39-706.16;710.34-712.11;713.50-715.27;737.40-739.17;740.55-741.94;772.96-774.72;776.27-778.02"),
    "S_II": ("502.80-503.69;531.62-532.52;542.83-543.73;544.93-545.83;560.16-561.07;563.55-564.45",
             "500.72-502.56;504.00-505.65;529.62-531.45;532.88-534.52;540.75-542.58;544.01-544.68;544.01-544.68;546.12-547.75;559.13-559.80;"
             "561.23-562.67;561.61-562.67;564.67-566.49"),
    "C2": ("514.60-516.70", "517.30-519.50"),
    "SiF": ("436.00-443.50", "430.00-434.50;445.00-449.50"),
}
QUANTITIES = ("F685", "F703", "F_sum", "S_II", "C2", "SiF", "total", "base", "F_rise",
              "F703_F685", "S_F", "F_total", "C2_total", "C2_F", "SiF_F")


def _intervals(s: str) -> list[tuple[float, float]]:
    return [tuple(float(v) for v in iv.split("-")) for iv in s.split(";")]


def _mask(wl: np.ndarray, intervals) -> np.ndarray:
    m = np.zeros(wl.shape, bool)
    for lo, hi in intervals:
        m |= (wl >= lo) & (wl <= hi)
    return m


def window_signal(X: np.ndarray, wl: np.ndarray, on, bg) -> np.ndarray:
    on, bg = _mask(wl, on), _mask(wl, bg)
    return X[..., on].sum(-1) - on.sum() * X[..., bg].mean(-1)


def line_signal(X: np.ndarray, wl: np.ndarray, center: float, half: float = 0.6, gap: float = 1.5, width: float = 1.0) -> np.ndarray:
    """Peak area of one line minus a flat background from two side windows, per frame."""
    on = (wl > center - half) & (wl < center + half)
    bg = ((wl > center - gap - width) & (wl < center - gap)) | ((wl > center + gap) & (wl < center + gap + width))
    return X[..., on].sum(-1) - on.sum() * X[..., bg].mean(-1)


def wavelength_correction(wl_raw: np.ndarray, spectrum: np.ndarray, search: float = 0.8) -> tuple[float, float]:
    """(a, b) with true = a + b * stored, from the F I peak positions (parabolic interpolation at the maximum)."""
    obs, ref = [], []
    for lam in F_LINES:
        m = np.flatnonzero((wl_raw > lam + RAW_SHIFT - search) & (wl_raw < lam + RAW_SHIFT + search))
        if m.size < 3:
            continue
        i = m[np.argmax(spectrum[m])]
        if 0 < i < len(wl_raw) - 1:
            y0, y1, y2 = spectrum[i - 1:i + 2]; den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            obs.append(wl_raw[i] + off * (wl_raw[i + 1] - wl_raw[i - 1]) / 2); ref.append(lam)
    b, a = np.polyfit(np.array(obs), np.array(ref), 1)
    return float(a), float(b)


def time_offset(t: np.ndarray, F: np.ndarray, trace: pd.DataFrame) -> float:
    """delta such that emission time = process time + delta (step 2 of the module docstring)."""
    tp = trace.t_abs.to_numpy()
    ref = (trace.Gas5Flow.to_numpy() / 600.0) * (trace.SourceRFLoadPower.to_numpy() > 1395)
    lo, hi = tp[0], tp[-1]

    def score(d):
        m = (t - d > lo) & (t - d < hi)
        return np.corrcoef(F[m], np.interp(t[m] - d, tp, ref))[0, 1]

    d0 = t[0] - tp[0]
    coarse = np.arange(d0 - 5, d0 + 5, 0.05); d1 = coarse[np.nanargmax([score(d) for d in coarse])]
    fine = np.arange(d1 - 0.1, d1 + 0.1, 0.002)
    return float(fine[np.nanargmax([score(d) for d in fine])])


def _crossing(ts, v, half, rising) -> float:
    k = np.flatnonzero((v[:-1] < half) & (v[1:] >= half)) if rising else np.flatnonzero((v[:-1] > half) & (v[1:] <= half))
    if not k.size:
        return np.nan
    j = k[0]
    return float(ts[j] + (half - v[j]) / (v[j + 1] - v[j]) * (ts[j + 1] - ts[j]))


def step_labels(t_proc: np.ndarray, F: np.ndarray, trace, cycles, samples, dt: float = 0.2):
    """Per frame: cycle number (-1 outside), step code (0 dep, 1 bt, 2 main, -1 other) and a mask of the frames used
    (step 3 of the module docstring)."""
    tp = trace.t_abs.to_numpy(); sub, cy = samples.substep.to_numpy(), samples.cycle.to_numpy()
    Fs = np.convolve(F, np.ones(3) / 3, "same")

    def edge(t0, rising):
        pre = (t_proc > t0 - 1.1) & (t_proc < t0 - 0.5); post = (t_proc > t0 + 0.1) & (t_proc < t0 + 0.8)
        w = (t_proc > t0 - 0.75) & (t_proc < t0 + 0.4)
        if pre.sum() < 3 or post.sum() < 3 or w.sum() < 4:
            return np.nan
        return _crossing(t_proc[w], Fs[w], (np.median(Fs[pre]) + np.median(Fs[post])) / 2, rising)

    rows = []
    for cr in cycles.itertuples():
        te = tp[int(cr.etch_start)]; idx = np.flatnonzero((cy == cr.cycle) & (sub == "etch_main"))
        ms, me = (tp[idx[0]], tp[idx[-1]] + dt) if idx.size else (np.nan, np.nan)
        rows.append(dict(cycle=cr.cycle, dep_start=tp[int(cr.dep_start)], te=te, ms=ms, me=me,
                         rise=edge(te, True), fall=edge(me, False) if np.isfinite(me) else np.nan))
    e = pd.DataFrame(rows)
    rise = e.rise.fillna(e.te + np.nanmedian(e.rise - e.te)).to_numpy()
    lag_f = np.nanmedian(e.fall - e.me); fall = e.fall.fillna(e.me + lag_f).to_numpy()
    off_ms, main_len = float(np.nanmean(e.ms - rise)), float(np.nanmean(e.me - e.ms))
    dep0 = np.r_[e.dep_start.iat[0] + lag_f, fall[:-1]]
    cyc = np.full(t_proc.size, -1, np.int16); blk = np.full(t_proc.size, -1, np.int8); ok = np.zeros(t_proc.size, bool)
    for i, c in enumerate(e.cycle.to_numpy()):
        for b, (a, z) in enumerate([(dep0[i], rise[i]), (rise[i], rise[i] + off_ms), (rise[i] + off_ms, rise[i] + off_ms + main_len)]):
            if not (np.isfinite(a) and np.isfinite(z)):
                continue
            m = (t_proc >= a) & (t_proc < z); cyc[m], blk[m] = c, b
            ok |= (t_proc >= a + EDGE_S) & (t_proc < z - EDGE_S)
    return cyc, blk, ok


def wafer_features(group: str, date: str, slot: int) -> pd.DataFrame:
    """The 45 emission features of one wafer, one row per cycle (index = cycle number)."""
    t, wl_raw, X = raw.oes_frames(date, slot)
    trace = raw.process_trace(group); cycles, info, samples = segment(trace)
    base = np.median(X, axis=1).astype(np.float32); X -= base[:, None]
    F = line_signal(X, wl_raw, F_MAIN + RAW_SHIFT).astype(np.float32)
    t_proc = t - time_offset(t, F, trace)
    cyc, blk, ok = step_labels(t_proc, F, trace, cycles, samples)
    n = int(cycles.cycle.max())
    spec = np.full((n, 3, X.shape[1]), np.nan, dtype=np.float32)
    for c in range(1, n + 1):
        for k in range(3):
            m = ok & (cyc == c) & (blk == k)
            if m.any():
                spec[c - 1, k] = X[m].mean(0)
    a, b = wavelength_correction(wl_raw, X[ok].mean(0).astype(np.float32)); wl = a + b * wl_raw
    out = {name: window_signal(spec, wl, _intervals(on), _intervals(bg)) for name, (on, bg) in WINDOWS.items()}
    out["total"] = spec[..., _mask(wl, [USABLE])].sum(-1)
    off, rise = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    for c in range(1, n + 1):
        for k in range(3):
            m = ok & (cyc == c) & (blk == k)
            if m.sum() >= 3:
                off[c - 1, k] = base[m].mean()
                tt = t_proc[m] - t_proc[m].mean(); rise[c - 1, k] = (tt @ (F[m] - F[m].mean())) / (tt @ tt) / abs(F[m].mean())
    out["base"], out["F_rise"] = off, rise
    df = pd.DataFrame({k: v.reshape(-1) for k, v in out.items()})
    df.insert(0, "step", np.tile(np.array(STEPS), n)); df.insert(0, "cycle", np.repeat(np.arange(1, n + 1), 3))
    ratio = lambda p, q: p / q.where(q > 0)          # noqa: E731  (a denominator <= 0 gives NaN)
    df["F703_F685"], df["S_F"], df["F_total"] = ratio(df.F703, df.F685), ratio(df.S_II, df.F_sum), ratio(df.F_sum, df.total)
    df["C2_total"], df["C2_F"], df["SiF_F"] = ratio(df.C2, df.total), ratio(df.C2, df.F_sum), ratio(df.SiF, df.F_sum)
    wide = df.pivot(index="cycle", columns="step", values=list(QUANTITIES))
    wide.columns = [f"oes|{q}|{s}" for q, s in wide.columns]
    return wide
