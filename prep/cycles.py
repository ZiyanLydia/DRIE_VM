"""Splitting each run into Bosch cycles, and each cycle into its steps, from the gas-flow readbacks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEP, ETCH, TRANS, OFF = "dep", "etch", "trans", "off"


@dataclass(frozen=True)
class Recipe:
    dep_gas: str = "Gas4Flow"
    etch_gas: str = "Gas5Flow"
    aux_gas: str = "Gas1Flow"
    source_power: str = "SourceRFLoadPower"
    platen_power: str = "PlatenRFLoadPower"
    dep_flow: float = 300.0          # sccm C4F8 when on
    etch_flow: float = 600.0         # sccm SF6 when on
    aux_flow: float = 150.0          # sccm auxiliary gas before the cycling
    power: float = 2790.0            # W source power at full power
    breakthrough_platen: float = 79.0  # W platen power during the breakthrough
    on_share: float = 0.5            # a gas is on above this share of its recipe flow; full power likewise
    strike_min_w: float = 50.0       # source power above this but below full power, with gas flowing: a failed strike
    min_window_s: float = 1.0        # a full-power run shorter than this is not the plasma window
    dt: float = 0.2                  # s between samples (5 Hz)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of the True runs of a mask."""
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def label_steps(trace: pd.DataFrame, rc: Recipe = Recipe()) -> np.ndarray:
    """Per sample: dep (C4F8 on, SF6 off), etch (SF6 on, C4F8 off), trans (either part-way), off."""
    c = trace[rc.dep_gas].to_numpy(float) / rc.dep_flow; s = trace[rc.etch_gas].to_numpy(float) / rc.etch_flow
    lab = np.full(c.shape, OFF, dtype=object)
    lab[(c >= rc.on_share) & (s < rc.on_share)] = DEP
    lab[(s >= rc.on_share) & (c < rc.on_share)] = ETCH
    lab[(lab == OFF) & ((c > 0.1) | (s > 0.1))] = TRANS
    return lab


def segment(trace: pd.DataFrame, rc: Recipe = Recipe()) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Returns
      cycles   one row per cycle (numbered from 1): sample indices of the deposition start and end, the etch start
               and end and the cycle end, and the step durations in seconds;
      info     per wafer: lead_in_etch_s, n_failed_strikes, n_cycles, the plasma window, and flags of anything
               outside the recipe's usual durations;
      samples  per sample: step label, cycle number (0 before cycle 1 inside the window, -1 outside the window) and
               sub-step (dep, etch_bt, etch_main, other)."""
    n = len(trace); step = label_steps(trace, rc)
    power = trace[rc.source_power].to_numpy(float); full = power > rc.on_share * rc.power
    aux_on = trace[rc.aux_gas].to_numpy(float) > rc.on_share * rc.aux_flow
    info: dict = dict(flags=[])
    windows = [r for r in runs(full) if (r[1] - r[0]) * rc.dt >= rc.min_window_s]
    if not windows:
        info["flags"].append("no plasma window")
        return pd.DataFrame(columns=["cycle"]), _finish(info), _samples(step, np.full(n, -1), trace, rc)
    w0, w1 = windows[0]
    info.update(window_start=int(w0), window_end=int(w1))
    if len(windows) > 1:
        info["flags"].append("more than one full-power run")

    inside = np.zeros(n, bool); inside[w0:w1] = True
    dep_runs = runs((step == DEP) & inside)
    # a deposition run that starts with the window while the auxiliary gas flows is the ignition, not a cycle
    if dep_runs and dep_runs[0][0] == w0 and aux_on[w0:dep_runs[0][1]].any():
        dep_runs.pop(0)
    low = (power[:w0] > rc.strike_min_w) & ~full[:w0] & (step[:w0] != OFF)
    info["n_failed_strikes"] = len(runs(low))

    rows, cyc = [], np.full(n, -1); cyc[w0:w1] = 0
    for k, (ds, de) in enumerate(dep_runs, start=1):
        nxt = dep_runs[k][0] if k < len(dep_runs) else w1
        etch = np.flatnonzero(step[de:nxt] == ETCH) + de
        es, ee = (int(etch[0]), int(etch[-1]) + 1) if etch.size else (de, de)
        cyc[ds:nxt] = k
        rows.append(dict(cycle=k, dep_start=int(ds), dep_end=int(de), etch_start=es, etch_end=ee, cycle_end=int(nxt),
                         dep_s=(de - ds) * rc.dt, etch_s=(ee - es) * rc.dt, period_s=(nxt - ds) * rc.dt))
    cycles = pd.DataFrame(rows)
    first = dep_runs[0][0] if dep_runs else w1
    info["lead_in_etch_s"] = float((step[w0:first] == ETCH).sum() * rc.dt)
    info["n_cycles"] = len(cycles)
    if len(cycles):
        body = cycles.iloc[:-1]                  # the last etch is cut when the plasma turns off
        for name, bad in (("deposition", cycles[(cycles.dep_s < 0.8) | (cycles.dep_s > 2.2)]),
                          ("etch", body[(body.etch_s < 3.6) | (body.etch_s > 5.4)]),
                          ("period", body[(body.period_s < 5.4) | (body.period_s > 6.6)])):
            if len(bad):
                info["flags"].append(f"unusual {name} in cycles {bad.cycle.tolist()}")
    else:
        info["flags"].append("no cycles")
    return cycles, _finish(info), _samples(step, cyc, trace, rc)


def _finish(info: dict) -> dict:
    info["flags"] = "; ".join(info["flags"])
    return info


def _samples(step, cyc, trace, rc: Recipe) -> pd.DataFrame:
    platen = trace[rc.platen_power].to_numpy(float)
    sub = np.where(step == DEP, "dep", "other").astype(object)
    etch = step == ETCH
    sub[etch & (platen > 0.75 * rc.breakthrough_platen)] = "etch_bt"
    sub[etch & (platen <= 0.75 * rc.breakthrough_platen)] = "etch_main"
    return pd.DataFrame({"step": step, "cycle": cyc, "substep": sub})
