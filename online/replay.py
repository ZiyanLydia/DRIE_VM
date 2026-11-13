"""The sequential replay: one stream in processing order, cold start, a policy that decides after each wafer whether
to measure it, results that come back D wafers later, a belief that learns only from the results that have come
back, and a coverage layer fed with the delayed, inverse-probability-weighted hits and misses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Stream
from .policy import Policy
from .session import Session, SessionConfig

ReplayConfig = SessionConfig


def replay(stream: Stream, O: np.ndarray, groups: np.ndarray, policy: Policy, cfg: SessionConfig, active=None) -> pd.DataFrame:
    s = Session(stream, O, groups, cfg, active); rows = []
    while True:
        s.issue(); s.decide(policy.probability(s.info())); rows.append(s.row())
        if not s.next():
            break
    return pd.DataFrame(rows)


def summarise(rows: pd.DataFrame, exclude_first_lot: bool = True) -> dict:
    """Scores over the labelled wafers after the first lot. `measured_fraction` is the fraction of the wafers that
    could be measured (those with a map in the dataset; a wafer without one can never be measured in a replay), over
    the whole stream, so that measure-all reads 1."""
    r = rows[rows.labelled & ((rows.lot > rows.lot.min()) if exclude_first_lot else True)]
    return dict(n=len(r), rmse_site=float(np.sqrt(np.mean(r.rmse_site ** 2))), rmse_mean=float(np.sqrt(np.mean(r.mean_err ** 2))),
                cover90_site=float(r.site_cov.mean()), cover90_mean=float(1 - r.miss_mean.mean()), cover90_site_qs=float(r.site_cov_qs.mean()),
                measured_fraction=float(rows[rows.labelled].measured.mean()), q_mean=float(r.q.mean()), out_rate=float(r.out.mean()), escape_rate=float(r.escape.mean()),
                p_out_mean=float(r.p_out.mean()))
