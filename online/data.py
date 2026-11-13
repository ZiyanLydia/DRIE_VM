"""Wafers in processing order with their maps, between-wafer facts and per-cycle features."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import os

ROOT = Path(__file__).resolve().parents[1]
# the feature files (wafers.csv, maps.csv, cycles.csv.gz, sites.csv, nine_point.csv, cycle_signals.npz), built from the
# raw dataset by prep/build_data.py (prep/) into data/features/ (git-ignored); DRIE_FEATURES overrides the folder.
CACHE = Path(os.environ.get("DRIE_FEATURES", ROOT / "data" / "features"))
TRAINING_LOTS = (1, 2, 3, 4, 5, 6, 7)
TESTING_LOTS = (8, 9, 10)
UNLOCK = ROOT / "results" / "TESTING_UNLOCK.json"


def testing_unlocked() -> bool:
    return UNLOCK.exists() and bool(json.loads(UNLOCK.read_text()).get("unlocked", False))


@dataclass
class Stream:
    keys: list                      # wafer keys in processing order
    lot: np.ndarray                 # lot number per wafer
    position: np.ndarray            # position id within the lot = slot, the order since the chamber clean (1..10)
    lead_in: np.ndarray             # lead-in etch seconds
    idle_excess_min: np.ndarray     # idle time before the wafer beyond the nominal break (minutes; 0 if unknown)
    n_failed_strikes: np.ndarray    # failed plasma strikes before the run
    maps: np.ndarray                # N x S measured depths, NaN rows for wafers without a map
    sites: list                     # site names (columns of maps)
    cycles: pd.DataFrame            # per-cycle features: key, cycle, feature columns
    xy_mm: np.ndarray | None = None  # S x 2 site coordinates (mm, wafer centre at 0), if the site table has them
    meta: dict = field(default_factory=dict)

    @property
    def r_mm(self) -> np.ndarray | None:
        """Distance of each site from the wafer centre (mm), computed from the coordinates."""
        return None if self.xy_mm is None else np.hypot(self.xy_mm[:, 0], self.xy_mm[:, 1])

    @property
    def n(self) -> int:
        return len(self.keys)

    @property
    def labelled(self) -> np.ndarray:
        return ~np.isnan(self.maps).any(axis=1)

    def lot_starts(self) -> list:
        return [i for i in range(self.n) if i == 0 or self.lot[i] != self.lot[i - 1]]


def load_stream(cache: Path = CACHE, lots="training", features: list | None = None) -> Stream:
    """lots: "training" (1-7), "testing" (8-10; needs the unlock), "all", or an explicit list of lot numbers."""
    cache = Path(cache)
    wafers = pd.read_csv(cache / "wafers.csv")
    if isinstance(lots, str):
        want = {"training": TRAINING_LOTS, "testing": TESTING_LOTS, "all": TRAINING_LOTS + TESTING_LOTS}.get(lots)
        if want is None:
            raise ValueError(f"unknown lots {lots!r}")
    else:
        want = tuple(int(x) for x in lots)
    if any(L in TESTING_LOTS for L in want) and not testing_unlocked():
        raise SystemExit(f"lots {sorted(set(want) & set(TESTING_LOTS))} are the testing set; closed until {UNLOCK.relative_to(ROOT)} records the unlock")
    wafers = wafers[wafers.lot.isin(want)].sort_values(["date", "slot"]).reset_index(drop=True)
    maps_df = pd.read_csv(cache / "maps.csv", index_col=0)
    sites = list(maps_df.columns)
    maps = np.full((len(wafers), len(sites)), np.nan)
    for i, k in enumerate(wafers.key):
        if k in maps_df.index:
            maps[i] = maps_df.loc[k].to_numpy(float)
    cols = None if features is None else ["key", "cycle"] + list(features)
    cycles = pd.read_csv(cache / "cycles.csv.gz", usecols=cols)
    cycles = cycles[cycles.key.isin(wafers.key)]
    xy_mm = None
    if (cache / "sites.csv").exists():
        st = pd.read_csv(cache / "sites.csv")
        if {"site", "x_mm", "y_mm"} <= set(st.columns):
            xy_mm = st.set_index("site").reindex(sites)[["x_mm", "y_mm"]].to_numpy(float)
    idle = wafers.idle_excess_min.to_numpy(float) if "idle_excess_min" in wafers else np.zeros(len(wafers))
    strikes = wafers.n_failed_strikes.to_numpy(float) if "n_failed_strikes" in wafers else np.zeros(len(wafers))
    return Stream(keys=list(wafers.key), lot=wafers.lot.to_numpy(int), position=wafers.slot.to_numpy(int),
                  lead_in=wafers.lead_in_etch_s.to_numpy(float), idle_excess_min=np.nan_to_num(idle), n_failed_strikes=np.nan_to_num(strikes),
                  maps=maps, sites=sites, cycles=cycles, xy_mm=xy_mm,
                  meta=dict(cache=str(cache), lots=list(want), dates=list(wafers.date)))
