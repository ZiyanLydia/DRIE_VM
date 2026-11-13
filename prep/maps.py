"""The measured depths (89-site maps)."""

from __future__ import annotations

import pandas as pd

from . import raw

OUTLIERS = (("2024-08-01_07", "B8"), ("2024-07-09_02", "K7"))


def neighbours(site: str, sites: list[str]) -> list[str]:
    col, row = raw.SITE_COLUMNS.index(site[0]), int(site[1:])
    cand = [f"{raw.SITE_COLUMNS[col + dc]}{row + dr}" for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= col + dc < len(raw.SITE_COLUMNS) and row + dr >= 1]
    return [s for s in cand if s in sites]


def maps_89(lots) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(wafers x 89 sites, a log of the replaced values)."""
    m = raw.depth_89(lots); sites = raw.site_table().site.tolist()
    maps = m.pivot(index="experiment_key", columns="site", values="si_etch")[sites].copy(); maps.index.name = "key"
    log = []
    for key, site in OUTLIERS:
        if key in maps.index:
            nb = neighbours(site, sites); new = float(maps.loc[key, nb].mean())
            log.append(dict(key=key, site=site, measured=float(maps.loc[key, site]), replaced_by=new, neighbours=";".join(nb)))
            maps.loc[key, site] = new
    return maps, pd.DataFrame(log)


def nine_point(lots) -> pd.DataFrame:
    """One row per wafer and 9-point site: key, lot, slot, loc_id, x_mm, y_mm, stepheight, oxide_etch, si_etch."""
    m = raw.depth_9(lots)
    out = pd.DataFrame(dict(key=m.experiment_key, lot=m.experiment_key.str.slice(0, 10).map(raw.lot_of_date()).astype(int),
                            slot=m.experiment_key.str.slice(11).astype(int), loc_id=m.loc_id, x_mm=m.x_mm, y_mm=m.y_mm,
                            stepheight=m.stepheight, oxide_etch=m.oxide_etch, si_etch=m.si_etch))
    return out.reset_index(drop=True)
