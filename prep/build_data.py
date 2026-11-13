"""Build data/features from the raw dataset. """

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online.data import TESTING_LOTS, TRAINING_LOTS
from prep import maps as MP
from prep import oes as OE
from prep import process as PR
from prep import raw
from prep import signals as SG
from prep.cycles import segment

NOMINAL_BREAK_S = 60.0     # the protocol's break between wafers (measured 41-44 s); idle beyond it is the input


def one_wafer(group: str, d: str, slot: int, key: str):
    signals = raw.live_signals(); trace = raw.process_trace(group); cycles, info, samples = segment(trace)
    pc = PR.per_cycle(trace, cycles, samples, signals)
    pc = pc.loc[pc.index < pc.index.max()]                                   # the last cycle is cut by the plasma turning off
    feats = pd.concat([pc, OE.wafer_features(group, d, slot).reindex(pc.index)], axis=1)
    feats.insert(0, "cycle", feats.index.to_numpy()); feats.insert(0, "key", key)
    return key, feats.reset_index(drop=True), info, SG.resample(trace, cycles, signals)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lots", default="training", help="training (1-7), all (1-10, needs the testing unlock) or a comma list")
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    lots = {"training": TRAINING_LOTS, "all": TRAINING_LOTS + TESTING_LOTS}.get(a.lots) or tuple(int(x) for x in a.lots.split(","))
    lots = raw.check_lots(lots)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: build into a new folder")
    out.mkdir(parents=True, exist_ok=True)
    groups = raw.process_groups(lots); print(len(groups), "wafers with a process trace in lots", lots)
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_wafer)(*g) for g in groups)
    lot = raw.lot_of_date(); idle = raw.idle_before(lots)
    wafers = pd.DataFrame([dict(key=k, lot=lot[d], slot=s, date=d, n_cycles=info["n_cycles"], lead_in_etch_s=info["lead_in_etch_s"],
                                n_failed_strikes=info["n_failed_strikes"], idle_excess_min=np.clip(idle.get(k, np.nan) - NOMINAL_BREAK_S, 0, None) / 60.0,
                                segmentation_flags=info["flags"]) for (g, d, s, k), (_, _, info, _) in zip(groups, res)])
    wafers.to_csv(out / "wafers.csv", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(out / "cycles.csv.gz", index=False)
    np.savez_compressed(out / "cycle_signals.npz", X=np.stack([r[3] for r in res]), keys=np.array([r[0] for r in res]), channels=np.array(raw.live_signals()))
    maps, log = MP.maps_89(lots); maps = maps.loc[[k for k in wafers.key if k in maps.index]]
    assert not maps.isna().any().any(), "a map has a missing site"
    maps.to_csv(out / "maps.csv")
    raw.site_table().to_csv(out / "sites.csv", index=False)
    MP.nine_point(lots).to_csv(out / "nine_point.csv", index=False)
    (out / "BUILD.md").write_text(
        f"# data/features build ({date.today().isoformat()})\n\nprep/build_data.py --lots {a.lots}; raw dataset at {raw.RAW.resolve()}.\n\n"
        f"- {len(wafers)} wafers with a process trace in lots {list(lots)}; {len(maps)} with an 89-site map\n"
        f"- {sum(len(r[1]) for r in res)} cycle rows, {res[0][1].shape[1] - 2} features per cycle\n"
        f"- wafers flagged by the segmentation: {int((wafers.segmentation_flags != "").sum())}\n\nReplaced depth values (measurement errors, prep/maps.py):\n\n"
        + "```\n" + log.to_string(index=False) + "\n```\n")
    print("written to", out)


if __name__ == "__main__":
    main()
