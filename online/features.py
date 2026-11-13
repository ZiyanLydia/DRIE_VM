"""The inputs of the belief."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import functional as FN
from .data import Stream

# id, quantity (plain name), per-cycle column(s), physical basis
CATALOGUE = [
    ("P1", "F supply: F I level, main etch", "oes|F_sum|main", "Herrick 2003; Koirala 2011; d'Agostino 1981; the review's P2, F I / source Vpp (Piejak 1992), folded in"),
    ("P2", "passivant/etchant balance: C2 / F I, deposition", "oes|C2_F|dep", "Osipov 2023; Labelle 2004"),
    ("P3", "passivant regime: C2 share of total emission, deposition", "oes|C2_total|dep", "Labelle 2004"),
    ("P4", "EEDF / window ratio: F703 / F685, main etch", "oes|F703_F685|main", "Lopaev 2017 (inference); ratio principle"),
    ("P5", "ion energy and flux: platen Vpp, breakthrough", "PlatenRFPeakToPeak|bt|mean", "Sobolewski 2004; Gray 1993"),
    ("P6", "ion energy and flux: platen Vpp, main etch", "PlatenRFPeakToPeak|main|mean", "Sobolewski 2004; Gray 1993"),
    ("P7", "platen load impedance: load capacitor position, main etch", "PlatenRFLoadCapacitor|main|mean", "Kim, Lee & Hong 2025; Lynn 2011"),
    ("P8", "source load in C4F8: source reflected power, deposition", "SourceRFReflectedPower|dep|mean", "Lynn 2011; Klimecky 2003; Lee & Kang 2003"),
    ("P9", "wafer thermal contact: He backside flow, main etch", "HeliumBPFlow|main|mean", "Tretheway & Aydil 1996; Yella 2026"),
    ("P10", "wall temperature: heater 2, main etch", "Heater2Temp|main|mean", "Nawaz 2024; Kawakami 2015"),
    ("P11", "wall temperature: heater 4, main etch", "Heater4Temp|main|mean", "Nawaz 2024; Kawakami 2015"),
    ("P12", "pumping and by-product load: foreline pressure, main etch", "ForeLinePressure|main|mean", "inference"),
]
PHYSICS_IDS = [c[0] for c in CATALOGUE]
COVARIATES = {"lead_in_etch_s": "lead_in", "idle_excess_min": "idle_excess_min", "n_failed_strikes": "n_failed_strikes"}   # the known settings (Gaddam 2005; Klimecky 2003): cache name -> Stream attribute
CLIP = 5.0
INPUT_SETS = ("maps_only", "schedule_only", "no_schedule", "physics", "all_features", "fpca")
SET_DESCRIPTION = {"maps_only": "no inputs at all: the belief learns from the returned maps only (baseline, site shape, edge sensitivity)",
                   "schedule_only": "position id within the lot, lot id, lead-in seconds, failed strikes, idle time; no sensors",
                   "no_schedule": "sensors (physics catalogue) and the known settings (lead-in, strikes, idle); no position id, no lot id",
                   "physics": "the full set: schedule, known settings and the run averages of the 12 physics features",
                   "all_features": "the schedule and known settings plus the run averages of all 177 per-cycle features, one shared prior std",
                   "fpca": "the schedule and known settings plus all descriptors of the functional embedding (Sayyed et al. 2026, online/functional.py), one shared prior std"}
SETS_WITH_INDICATORS = ("schedule_only", "physics", "all_features", "fpca")


def standardise_causal(X: np.ndarray, clip: float = CLIP) -> np.ndarray:
    """Running mean/sd over wafers 1..n (the current wafer's own sensors included: no labels involved)."""
    Xs = np.zeros_like(X)
    for n in range(len(X)):
        past = X[: n + 1]
        mu_, sd_ = np.nanmean(past, 0), np.nanstd(past, 0)
        x = np.where(np.isnan(X[n]), mu_, X[n])
        Xs[n] = np.clip(np.where(sd_ > 1e-9, (x - mu_) / np.where(sd_ > 1e-9, sd_, 1.0), 0.0), -clip, clip)
    return Xs


def per_cycle_series(stream: Stream, columns) -> np.ndarray:
    """N x C array (NaN-padded to the longest run) of a per-cycle quantity; a pair of columns gives their ratio."""
    cy = stream.cycles; C = int(cy.cycle.max())
    out = np.full((stream.n, C), np.nan)
    piv = {}
    for col in ([columns] if isinstance(columns, str) else list(columns)):
        piv[col] = cy.pivot(index="key", columns="cycle", values=col).reindex(stream.keys).reindex(columns=range(1, C + 1)).to_numpy(float)
    if isinstance(columns, str):
        out = piv[columns]
    else:
        num, den = piv[columns[0]], piv[columns[1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.abs(den) > 1e-9, num / den, np.nan)
    return out


def run_average(X: np.ndarray) -> np.ndarray:
    """Per wafer, the mean of a per-cycle series over all cycles of the run."""
    with np.errstate(all="ignore"):
        return np.nanmean(X, 1)


@dataclass
class BlindSummary:
    """Everything decided without depth, on the training wafers: the columns of the all-features set and the
    functional basis."""
    all_columns: list = field(default_factory=list)    # the per-cycle feature columns of the all-features set
    functional: FN.FunctionalBasis | None = None       # the functional embedding's basis (None: no cycle_signals.npz)


def blind_preprocess(stream: Stream) -> BlindSummary:
    """On the training stream: the per-cycle columns that are mostly present and not constant, and the functional
    basis (online/functional.py)."""
    bs = BlindSummary()
    cy = stream.cycles
    bs.all_columns = [c for c in cy.columns if c not in ("key", "cycle") and cy[c].notna().mean() > 0.5 and cy[c].std() > 1e-9]
    cache = Path(stream.meta.get("cache", ""))
    if (cache / "cycle_signals.npz").exists():
        bs.functional = FN.fit(*FN.load_signals(cache, stream.keys))
    return bs


N_POSITIONS = 10


def _structural(stream: Stream, O, cols, groups, lots=None, indicators: bool = True):
    """The indicators, in two parts: the position id within the lot, one indicator per position (the drift over a lot
    shared by all lots, S-shaped, not a line); the lot id, one indicator per lot (the level each lot starts from after
    the chamber clean). What each lot does on its own beyond these was tested and left out."""
    cols, groups = list(cols), list(groups)
    if not indicators:
        return O, cols, np.array(groups)
    pos = np.minimum(stream.position, N_POSITIONS)
    for k in range(1, N_POSITIONS + 1):
        O = np.c_[O, (pos == k).astype(float)]; cols.append(f"position {k} indicator"); groups.append("position")
    lots = list(dict.fromkeys(stream.lot.tolist())) if lots is None else list(lots)
    for L in lots:
        O = np.c_[O, (stream.lot == L).astype(float)]; cols.append(f"lot {L} indicator"); groups.append("lot")
    return O, cols, np.array(groups)


def input_set(stream: Stream, bs: BlindSummary, which: str = "physics", lots=None):
    """Observation matrix (N x P), column names and group labels for one pre-named input set."""
    if which not in INPUT_SETS:
        raise ValueError(f"unknown input set {which!r}; one of {INPUT_SETS}")
    if which == "maps_only":
        return np.zeros((stream.n, 0)), [], np.array([], dtype=object)
    cov = np.column_stack([getattr(stream, attr) for attr in COVARIATES.values()]).astype(float)
    cov_names, cov_groups = list(COVARIATES), ["covariate"] * len(COVARIATES)
    blocks, names, groups = [cov], cov_names, cov_groups
    cat = {cid: (name, cols) for cid, name, cols, basis in CATALOGUE}
    if which in ("physics", "no_schedule"):
        for cid in PHYSICS_IDS:
            name, cols = cat[cid]
            blocks.append(run_average(per_cycle_series(stream, cols))[:, None]); names.append(f"{cid} {name} | run average"); groups.append("physics")
    elif which == "all_features":
        L = np.column_stack([run_average(per_cycle_series(stream, c)) for c in bs.all_columns])
        blocks.append(L); names += [f"{c} | run average" for c in bs.all_columns]; groups += ["all"] * L.shape[1]
    elif which == "fpca":
        if bs.functional is None:
            raise ValueError("the fpca set needs cycle_signals.npz in the feature cache (prep/build_data.py)")
        E, enames = FN.descriptors(FN.load_signals(stream.meta["cache"], stream.keys)[0], bs.functional)
        blocks.append(E); names += enames; groups += ["fpca"] * E.shape[1]
    O = standardise_causal(np.column_stack(blocks))
    return _structural(stream, O, names, groups, lots, indicators=which in SETS_WITH_INDICATORS)


def observation_matrix(stream: Stream, which: str = "physics", bs: BlindSummary | None = None, lots=None):
    """Convenience: blind preprocessing on the stream itself (training use) then the input set."""
    return input_set(stream, bs if bs is not None else blind_preprocess(stream), which, lots)
