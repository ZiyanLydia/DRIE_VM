"""Reading the raw dataset (file names as in the Zenodo record)."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from online.data import ROOT, TESTING_LOTS, testing_unlocked

RAW = Path(os.environ.get("DRIE_RAW", ROOT / "data" / "raw"))
PREFIX = "Stat3_Etch_MV_"          # every process-signal name starts with this ("MV" = measured value)
GRID_MM = 19.0                     # Wafer_layout.pdf: the sites sit on a 19 mm grid
SITE_COLUMNS = "ABCDEFGHIJK"       # grid column letter -> x; column F is x = 0
SITE_ROW0 = 6                      # grid row number -> y; row 6 is y = 0, row 2 is y = +76 mm
# process signals that carry nothing in this dataset: constant, always zero, a stuck reading, or a status code
DEAD_SIGNALS = ("EpdIntensity", "Gas3Flow", "Gas8Flow", "Heater1Temp", "SourceRF2LoadPower", "SourceRF2ReflectedPower",
                "SourceRF2PeakToPeak", "SourceRF2TuningCapacitor", "SourceRFTuningCapacitor")


def path(name: str) -> Path:
    p = RAW / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: set DRIE_RAW to the folder with the raw dataset or link it to data/raw")
    return p

def lot_table() -> pd.DataFrame:
    """One row per lot: lot, date (YYYY-MM-DD), conditioning text, its number of repeats and surface."""
    raw = pd.read_excel(path("Lot_status.xlsx"), header=None)
    rows = []
    for _, r in raw.iloc[1:].iterrows():
        m = re.fullmatch(r"Lot\s+(\d+)", str(r[0]).strip())
        if m is None:
            break
        day = re.sub(r"(\d+)(st|nd|rd|th)", r"\1", str(r[1]).strip())
        date = pd.to_datetime(day, format="%d %B %Y", errors="coerce")
        if pd.isna(date):
            date = pd.to_datetime(day, format="%d %b %Y")
        cond = re.fullmatch(r"(\d+)C(?:-(Si|SiO2))?", re.sub(r"\s+", "", str(r[4])))
        rows.append(dict(lot=int(m.group(1)), date=date.strftime("%Y-%m-%d"), conditioning=str(r[4]).strip(),
                         cond_repeats=int(cond.group(1)), cond_surface={None: "chuck", "Si": "Si", "SiO2": "SiO2"}[cond.group(2)]))
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def lot_of_date() -> dict:
    return dict(zip(*lot_table()[["date", "lot"]].to_numpy().T))


def allowed(lot: int) -> bool:
    """A testing lot is readable only after the testing unlock."""
    return int(lot) not in TESTING_LOTS or testing_unlocked()


def check_lots(lots) -> tuple:
    lots = tuple(int(x) for x in lots)
    closed = sorted(set(lots) & set(TESTING_LOTS))
    if closed and not testing_unlocked():
        raise SystemExit(f"lots {closed} are the testing set; closed until results/TESTING_UNLOCK.json records the unlock")
    return lots


def key_of(date: str, slot: int) -> str:
    """The wafer key used by the depth files, e.g. '2024-07-02_03'."""
    return f"{date}_{slot:02d}"


@lru_cache(maxsize=1)
def process_decoder() -> np.ndarray:
    with Dataset(path("Dictionary_process.nc")) as d:
        return np.asarray(d["data"][:], dtype=np.float64)


def process_groups(lots) -> list[tuple[str, str, int, str]]:
    """(group, date, slot, key) of every wafer of `lots` that has a process trace, in processing order."""
    lots = check_lots(lots); lot = lot_of_date(); out = []
    with Dataset(path("Process_data.nc")) as ds:
        for g in ds.groups:
            m = re.fullmatch(r"Day_(\d{4})_(\d{2})_(\d{2})_Wafer_(\d{2})", g)
            date, slot = f"{m.group(1)}-{m.group(2)}-{m.group(3)}", int(m.group(4))
            if lot.get(date) in lots:
                out.append((g, date, slot, key_of(date, slot)))
    return sorted(out, key=lambda r: (r[1], r[2]))


@lru_cache(maxsize=1)
def live_signals() -> tuple[str, ...]:
    """The process signals present in every wafer (lot 1 carries 13 extra ones), minus the dead ones: 22 signals."""
    with Dataset(path("Process_data.nc")) as ds:
        lists = [[c.removeprefix(PREFIX) for c in ds.groups[g]["feature"][:]] for g in ds.groups]
    common = [c for c in lists[0] if all(c in other for other in lists[1:])]
    return tuple(c for c in common if c not in DEAD_SIGNALS)


def process_trace(group: str) -> pd.DataFrame:
    """The decoded 5 Hz trace of one wafer: 't' (s since its first sample), 't_abs' (s, the file's clock), then the
    live process signals."""
    m = re.fullmatch(r"Day_(\d{4})_(\d{2})_(\d{2})_Wafer_\d{2}", group)
    if not allowed(lot_of_date()[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"]):
        raise SystemExit(f"{group} belongs to a testing lot; closed until the testing unlock")
    with Dataset(path("Process_data.nc")) as ds:
        g = ds.groups[group]
        codes = np.asarray(g["data"][:]); t = np.asarray(g["times"][:], dtype=np.float64)
        names = [c.removeprefix(PREFIX) for c in g["feature"][:]]
    if (codes == 65535).any():
        raise ValueError(f"{group}: fill values in the trace")
    df = pd.DataFrame(process_decoder()[codes], columns=names)[list(live_signals())]
    df.insert(0, "t_abs", t); df.insert(0, "t", t - t[0])
    return df


@lru_cache(maxsize=1)
def oes_decoder() -> np.ndarray:
    with Dataset(path("Dictionary_OES.nc")) as d:
        return np.asarray(d["data"][:], dtype=np.float32)


def oes_file(date: str) -> Path:
    if not allowed(lot_of_date()[date]):
        raise SystemExit(f"the emission file of {date} belongs to a testing lot; closed until the testing unlock")
    return path(f"Day_{date.replace('-', '_')}.nc")


def oes_frames(date: str, slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(absolute UTC seconds, wavelengths as stored, decoded frames n x 3648, float32). The decoded values are
    already dark-subtracted (negative values occur)."""
    with Dataset(oes_file(date)) as ds:
        g = ds.groups[f"Wafer_{slot:02d}"]
        t = np.asarray(g["times"][:], dtype=np.float64); wl = np.asarray(g["wavelengths"][:], dtype=np.float64)
        X = oes_decoder()[np.asarray(g["data"][:])]
    return t, wl, X


def idle_before(lots) -> pd.Series:
    """Per wafer key: seconds from the end of the previous wafer's emission record to the start of this one's, on
    the same day (NaN for the first wafer of a lot: the end of the conditioning run is not recorded). Only the time
    stamps are read."""
    rows = []
    for date in sorted(d for d, L in lot_of_date().items() if L in check_lots(lots)):
        with Dataset(oes_file(date)) as ds:
            for g in ds.groups:
                t = np.asarray(ds.groups[g]["times"][:], dtype=float)
                rows.append(dict(date=date, slot=int(g[-2:]), start=t[0], end=t[-1]))
    o = pd.DataFrame(rows).sort_values(["date", "slot"]).reset_index(drop=True)
    o["idle_s"] = o.start - o.groupby("date").end.shift()
    return pd.Series(o.idle_s.to_numpy(), index=[key_of(d, s) for d, s in zip(o.date, o.slot)])


def site_label(x_mm: float, y_mm: float) -> str:
    """Grid label in the convention of Wafer_layout.pdf (F6 = centre)."""
    return f"{SITE_COLUMNS[int(round(x_mm / GRID_MM)) + SITE_COLUMNS.index('F')]}{SITE_ROW0 - int(round(y_mm / GRID_MM))}"


def depth_89(lots) -> pd.DataFrame:
    """The 89-point file, rows of `lots` only, with x_mm, y_mm and the site label."""
    lots = check_lots(lots)
    df = pd.read_csv(path("Si_Oxide_etch_89_points.csv"))
    df = df[df.experiment_key.str.slice(0, 10).map(lot_of_date()).isin(lots)].copy()
    df["x_mm"], df["y_mm"] = df.X / 1000.0, df.Y / 1000.0
    df["site"] = [site_label(x, y) for x, y in zip(df.x_mm, df.y_mm)]
    return df


def depth_9(lots) -> pd.DataFrame:
    """The 9-point file, rows of `lots` only. Nine rows carry no wafer key, lot or wafer number and are dropped
    (they cannot be matched to a wafer)."""
    lots = check_lots(lots)
    df = pd.read_csv(path("Si_Oxide_etch_9_points.csv")).dropna(subset=["experiment_key"])
    df = df[df.experiment_key.str.slice(0, 10).map(lot_of_date()).isin(lots)].copy()
    df["x_mm"], df["y_mm"] = df.X / 1000.0, df.Y / 1000.0
    return df


def site_table() -> pd.DataFrame:
    """The 89 sites (label, x_mm, y_mm), top row first, left to right; taken from the training lots' rows."""
    m = depth_89((1,))
    return m[["site", "x_mm", "y_mm"]].drop_duplicates().sort_values(["y_mm", "x_mm"], ascending=[False, True]).reset_index(drop=True)
