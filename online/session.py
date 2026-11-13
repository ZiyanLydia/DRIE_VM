"""One sequential session over a stream, one wafer at a time, shared by RL environment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import coverage as CV
from . import model as M
from .data import Stream


@dataclass
class SessionConfig:
    delay: int | str = 1          # fixed number of wafers, or "random" (uniform 0..delay_max per wafer)
    delay_max: int = 3
    pi_min: float = 0.1           # the probability of measuring a wafer when the prediction is confident: the policy's probability is raised to at least this value before the coin is drawn (the coverage guarantee needs it)
    alpha: float = 0.1            # allowed miss rate of the intervals
    calibration: str = "aci"      # none | aci
    gamma: float = 0.1            # ACI step: 0.2 (chosen under random measuring) collapses the multiplier under a selective rule, which ticks it down every wafer and corrects it only on audited misses; 0.1 is stable on the real stream
    q_min: float = 0.5            # the interval multiplier never shrinks below this (the intervals can be at most 1/q_min times narrower than the belief's own)
    hold_stds: dict | None = None  # stds to hold fixed instead of re-learning them (RL training and the coverage check, for speed only)
    tol: float = 0.3              # tolerance (um) on the mean depth: a wafer off by more than this is 'out'; out and unmeasured = an escape
    seed: int = 0


class Session:
    """Usage: s = Session(...); for t in range(s.n): pred, q = s.issue(); ...; s.decide(pi) -> measured; s.next()."""

    def __init__(self, stream: Stream, O: np.ndarray, groups: np.ndarray, cfg: SessionConfig, active=None):
        self.stream, self.O, self.groups, self.cfg, self.active = stream, O, np.asarray(groups), cfg, active
        self.rng = np.random.default_rng(cfg.seed)
        self.Y, self.n, self.S = stream.maps, stream.n, stream.maps.shape[1]
        self.labelled = stream.labelled; self.starts = set(stream.lot_starts())
        self.stds = M.start_stds(self.groups) if cfg.hold_stds is None else {**M.start_stds(self.groups), **cfg.hold_stds}
        self.belief = M.Belief(self.groups, self.S, self.stds, active).fit([])
        self.cov = CV.make(cfg.calibration, cfg.alpha, cfg.gamma, cfg.q_min); self.cov_site = CV.make(cfg.calibration, cfg.alpha, cfg.gamma, cfg.q_min)
        self.pairs, self.pending, self.issued = [], [], {}
        self.t, self.n_lots_done, self.n_measured = 0, 0, 0
        self.last = None

    def _lot_start(self):
        """Count the completed lots: they decide which stds the maps can identify (`model.m1_keys`, `model.m2_keys`)."""
        if self.t in self.starts and self.t > 0:
            self.n_lots_done += 1

    def _relearn(self):
        """After a map returns: every std by the marginal likelihood (unless held), then both posteriors from every
        returned map."""
        if self.cfg.hold_stds is None:
            self.stds = M.learn_stds(self.groups, self.pairs, self.n_lots_done, self.stds, self.active)
        self.belief = M.Belief(self.groups, self.S, self.stds, self.active).fit(self.pairs)

    def _deliver(self):
        arrived = [p for p in self.pending if p[0] <= self.t]; self.pending = [p for p in self.pending if p[0] > self.t]
        for _, j in sorted(arrived, key=lambda p: p[1]):
            self.pairs.append((self.O[j], self.Y[j], None))
            miss, pi, score, state, s_miss, s_score, s_state = self.issued.pop(j); self.cov.feedback(miss, pi, score, state); self.cov_site.feedback(s_miss, pi, s_score, s_state)
        if arrived:
            self._relearn()

    def issue(self):
        """Lot-start bookkeeping, delivery of the results back by now, then the prediction for the current wafer."""
        self._lot_start(); self._deliver()
        t = self.t; pred = self.belief.predict(self.O[t]); q = self.cov.multiplier(); cov_state = self.cov.state(); self.cov.tick(); y = self.Y[t]; lab = bool(self.labelled[t])
        qs = self.cov_site.multiplier(); s_state = self.cov_site.state(); self.cov_site.tick()
        sd_mean = max(q * pred.mean_depth_sd, 1e-9)
        p_out = float(math.erfc(self.cfg.tol / (sd_mean * math.sqrt(2.0))))          # P(|error of the mean depth| > tol) under the issued belief
        if lab:
            e = pred.mean - y; z = e / pred.sd; half = q * M.Z90 * pred.sd; me = float(pred.mean_depth - y.mean())
            inside = np.abs(e) <= half; r = self.stream.r_mm; inside_s = np.abs(e) <= qs * M.Z90 * pred.sd
            d = dict(z=z, score=float(abs(me) / max(M.Z90 * pred.mean_depth_sd, 1e-9)), rmse_site=float(np.sqrt(np.mean(e ** 2))), mean_err=me, site_cov=float(inside.mean()),
                     site_cov_inner=float(inside[r <= 60].mean()) if r is not None else np.nan, site_cov_edge=float(inside[r >= 80].mean()) if r is not None else np.nan,
                     miss_mean=float(abs(me) > q * M.Z90 * pred.mean_depth_sd), out=bool(abs(me) > self.cfg.tol),
                     site_cov_qs=float(inside_s.mean()), site_score=np.abs(e) / np.maximum(M.Z90 * pred.sd, 1e-9))
        else:
            d = dict(z=None, score=np.nan, rmse_site=np.nan, mean_err=np.nan, site_cov=np.nan, site_cov_inner=np.nan, site_cov_edge=np.nan, miss_mean=np.nan, out=False,
                     site_cov_qs=np.nan, site_score=None)
        self.last = dict(t=t, pred=pred, q=q, cov_state=cov_state, q_site=qs, site_state=s_state, lab=lab, p_out=p_out, **d)
        return pred, q

    def info(self) -> dict:
        t, L = self.t, self.last
        return dict(t=t, lot=int(self.stream.lot[t]), position=int(self.stream.position[t]), lot_start=t in self.starts, n_back=len(self.pairs),
                    n_pending=len(self.pending), n_measured=self.n_measured, pred=L["pred"], q=L["q"], p_out=L["p_out"], spend=self.n_measured / max(t, 1), session=self)

    def decide(self, pi: float) -> bool:
        """The policy's probability of measuring the current wafer; it is raised here to at least pi_min, the probability of measuring a wafer when the prediction is confident; the coin is drawn."""
        pi = float(np.clip(pi, self.cfg.pi_min, 1.0)); L = self.last
        measure = bool(self.rng.random() < pi) and L["lab"]
        D = int(self.rng.integers(0, self.cfg.delay_max + 1)) if self.cfg.delay == "random" else int(self.cfg.delay)
        if measure:
            self.n_measured += 1; self.pending.append((self.t + 1 + D, self.t)); self.issued[self.t] = (L["miss_mean"], pi, L["score"], L["cov_state"], 1.0 - L["site_cov_qs"], L["site_score"], L["site_state"])
        L.update(pi=pi, measured=measure, delay=D if measure else -1, escape=bool(L["out"] and not measure))
        return measure

    def row(self) -> dict:
        t, L, st = self.t, self.last, self.stream; y = self.Y[t]
        return dict(t=t, key=st.keys[t], lot=int(st.lot[t]), position=int(st.position[t]), labelled=L["lab"], n_back=len(self.pairs),
                    pred_mean=L["pred"].mean_depth, pred_sd=L["pred"].mean_depth_sd, q=L["q"], meas_mean=float(y.mean()) if L["lab"] else np.nan,
                    mean_err=L["mean_err"], rmse_site=L["rmse_site"], site_cov=L["site_cov"], site_cov_inner=L["site_cov_inner"], site_cov_edge=L["site_cov_edge"], miss_mean=L["miss_mean"], pi=L["pi"], measured=L["measured"],
                    q_site=L["q_site"], site_cov_qs=L["site_cov_qs"],
                    delay=L["delay"], p_out=L["p_out"], out=L["out"], escape=L["escape"], mean_depth_noise_sd=self.stds["Wbar"], site_noise_sd=self.stds["site_noise"], new_lot_sd=self.stds["new_lot"],
                    physics_sd=self.stds.get("std:physics", float("nan")), position_sd=self.stds.get("std:position", float("nan")), covariate_sd=self.stds.get("std:covariate", float("nan")),
                    gain_sd=self.stds["gain"])

    def next(self) -> bool:
        self.t += 1
        return self.t < self.n
