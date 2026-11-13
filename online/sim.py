"""Synthetic wafer streams: the fitted generator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Stream
from .features import _structural, standardise_causal


# the fitted generator
@dataclass
class FittedParams:
    """The fitted generator."""
    # Model 1's system: Wbar = const + lot level + profile[position] + lead_coef (lead - lead_mean) + strike_coef (strikes - strike_mean) + H
    const: float                    # um
    lot_sd: float                   # sd of a new lot's level (um)
    profile: np.ndarray             # level by position id (um), mean 0 over the positions
    lead_coef: float                # um per lead-in second
    strike_coef: float              # um per failed strike
    # the hidden chamber state H: correlated along the lot, larger on the first wafer of a lot
    h_sd_first: float               # sd of H at position 1 (um)
    h_sd_rest: float                # sd of H at positions 2-10 (um)
    h_rho: float                    # correlation of H (standardised) from one wafer to the next within a lot
    # Model 2: W(s) = g(s) Wbar + c(s) + p_L(s) + e(s)
    site_gain: np.ndarray           # g(s), mean 1
    site_offset: np.ndarray         # c(s) (um), with mean(g) = 1 and mean(c) = 0 the map averages to Wbar
    site_lot_sd: float              # sigma_Z(lot): sd of each lot's own site pattern p_L(s) (um)
    site_noise: np.ndarray          # sigma_e(s) (um)
    sites: list
    xy_mm: np.ndarray               # site coordinates (mm)
    # the known chamber state's draws
    lead_values: np.ndarray         # lead-in etch seconds and their frequencies in the training lots
    lead_probs: np.ndarray
    lead_mean: float
    strikes_given_lead: dict        # lead-in value -> (values, probabilities) of the failed-strike count
    strike_mean: float
    # the sensors: S = A_SK K + A_SH H + eps_S, in units of each sensor's training sd
    sensor_names: list
    sensor_pos: np.ndarray          # response per um of the position profile (A_SK, the position part)
    sensor_h: np.ndarray            # response per um of H (A_SH)
    sensor_lead: np.ndarray         # response per lead-in second (A_SK)
    sensor_strike: np.ndarray       # response per failed strike (A_SK)
    sensor_cov: np.ndarray          # Sigma_S, the covariance of eps_S
    sensor_lot_offset_sd: np.ndarray  # each sensor's own lot-to-lot offset (sd units); used only as an aging stress
    sensor_lot_offset_rho: np.ndarray # its persistence from one lot to the next
    sensor_lot_offset_corr: np.ndarray  # its correlation across sensors
    wafers_per_lot: int = 10
    source: dict = field(default_factory=dict)

    @property
    def r_mm(self) -> np.ndarray:
        """Distance of each site from the wafer centre (mm), computed from the coordinates."""
        return np.hypot(self.xy_mm[:, 0], self.xy_mm[:, 1])

    def to_json(self) -> dict:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            elif k == "strikes_given_lead":
                d[k] = {str(a): [list(map(float, x)), list(map(float, p))] for a, (x, p) in v.items()}
            else:
                d[k] = v
        return d


def _system_fit(Y, lot, pos, lead_c, strike_c, n_pos):
    """Model 1's system on the known chamber state."""
    lots = list(dict.fromkeys(lot.tolist()))
    X = np.c_[np.column_stack([(lot == L).astype(float) for L in lots]), np.column_stack([(pos == k).astype(float) for k in range(1, n_pos + 1)]), lead_c, strike_c]
    coef = np.linalg.lstsq(X, Y.mean(1), rcond=None)[0]; H = Y.mean(1) - X @ coef
    dof = 1.0 - np.einsum("ij,ji->i", X, np.linalg.pinv(X))
    return lots, coef, H, dof


def fit_generator(stream: Stream, bs=None) -> FittedParams:
    """Estimate every size of the fitted generator from a labelled stream (the training lots)."""
    from .features import CATALOGUE, N_POSITIONS, PHYSICS_IDS, blind_preprocess, input_set, per_cycle_series, run_average
    from .policy import MeasureAll
    from .session import Session, SessionConfig
    bs = blind_preprocess(stream) if bs is None else bs
    lab = stream.labelled; Y = stream.maps[lab]; lot = stream.lot[lab]; pos = np.minimum(stream.position[lab], N_POSITIONS)
    lead_mean = float(stream.lead_in.mean()); lead_c = stream.lead_in[lab] - lead_mean
    strike_mean = float(stream.n_failed_strikes.mean()); strike_c = stream.n_failed_strikes[lab].astype(float) - strike_mean
    # 1. Model 1's system and the hidden state
    lots, coef, H, dof = _system_fit(Y, lot, pos, lead_c, strike_c, N_POSITIONS)
    lot_levels = coef[: len(lots)]; profile = coef[len(lots): len(lots) + N_POSITIONS]; lead_coef = float(coef[-2]); strike_coef = float(coef[-1])
    lot_levels = lot_levels + profile.mean(); profile = profile - profile.mean()
    const = float(lot_levels.mean()); lot_levels = lot_levels - const
    first = pos == 1
    h_sd_first = float(np.sqrt(np.sum(H[first] ** 2) / np.sum(dof[first]))); h_sd_rest = float(np.sqrt(np.sum(H[~first] ** 2) / np.sum(dof[~first])))
    u = H / np.where(first, h_sd_first, h_sd_rest)
    pairs = [(u[i], u[i - 1]) for i in range(1, len(u)) if lot[i] == lot[i - 1] and pos[i] == pos[i - 1] + 1]
    h_rho = float(np.clip(np.corrcoef(np.array(pairs).T)[0, 1], 0.0, 0.9)) if len(pairs) > 5 else 0.0
    # 2. Model 2 from the fitted belief
    O, names, groups = input_set(stream, bs, "physics")
    sess = Session(stream, O, groups, SessionConfig(delay=0, calibration="none")); pol = MeasureAll()
    while True:
        sess.issue(); sess.decide(pol.probability(sess.info()))
        if not sess.next():
            break
    b = sess.belief; g_raw = b.site_gain()[0]; c_raw = b.site_offset(); w0 = float(Y.mean())
    g = g_raw / g_raw.mean(); c = c_raw + (g_raw - g) * w0; c = c - c.mean()
    site_noise = np.asarray(sess.stds.get("site_noise_sites", np.full(len(g), sess.stds["site_noise"])), float)
    # 3. the sensors
    cat = {cid: (name, cols) for cid, name, cols, basis in CATALOGUE}
    Z, snames = [], []
    for cid in PHYSICS_IDS:
        name, cols = cat[cid]; a = run_average(per_cycle_series(stream, cols))
        z = (a - np.nanmean(a)) / max(np.nanstd(a), 1e-9); Z.append(np.nan_to_num(z)); snames.append(f"{cid} {name} | run average")
    Z = np.column_stack(Z)[lab]
    lot_dummies = np.column_stack([(lot == L).astype(float) for L in lots])
    Xs = np.c_[profile[pos - 1], H, lead_c, strike_c, lot_dummies]; B = np.linalg.lstsq(Xs, Z, rcond=None)[0]; R = Z - Xs @ B
    lot_off = B[4:]; lot_off = lot_off - lot_off.mean(0, keepdims=True); off_sd = lot_off.std(0, ddof=1)
    off_rho = np.array([np.clip(np.corrcoef(lot_off[:-1, k], lot_off[1:, k])[0, 1], 0.0, 0.95) if off_sd[k] > 1e-9 else 0.0 for k in range(lot_off.shape[1])])
    off_corr = np.corrcoef(lot_off.T) if lot_off.shape[0] > 2 else np.eye(lot_off.shape[1]); off_corr = np.nan_to_num(off_corr) + 1e-6 * np.eye(lot_off.shape[1])
    sensor_cov = np.cov(R.T, ddof=Xs.shape[1]) + 1e-6 * np.eye(Z.shape[1])
    lv, lc = np.unique(stream.lead_in, return_counts=True)
    strikes = {}
    for a in lv:
        sv, sc = np.unique(stream.n_failed_strikes[stream.lead_in == a], return_counts=True); strikes[float(a)] = (sv.astype(float), sc / sc.sum())
    return FittedParams(const=const, lot_sd=float(lot_levels.std(ddof=1)), profile=profile, lead_coef=lead_coef, strike_coef=strike_coef,
                        h_sd_first=h_sd_first, h_sd_rest=h_sd_rest, h_rho=h_rho,
                        site_gain=g, site_offset=c, site_lot_sd=float(sess.stds["site:lot"]), site_noise=site_noise, sites=list(stream.sites), xy_mm=np.asarray(stream.xy_mm, float),
                        lead_values=lv.astype(float), lead_probs=lc / lc.sum(), lead_mean=lead_mean, strikes_given_lead=strikes, strike_mean=strike_mean,
                        sensor_names=snames, sensor_pos=B[0], sensor_h=B[1], sensor_lead=B[2], sensor_strike=B[3], sensor_cov=sensor_cov,
                        sensor_lot_offset_sd=off_sd, sensor_lot_offset_rho=off_rho, sensor_lot_offset_corr=off_corr,
                        source=dict(lots=lots, n_wafers=int(lab.sum()), lot_levels=lot_levels.tolist(), stds={k: float(v) for k, v in sess.stds.items() if np.isscalar(v)}))


class FittedGenerator:
    """Synthetic streams from the fitted sizes."""

    def __init__(self, params: FittedParams, rng: np.random.Generator, multipliers: dict | None = None, shocks: dict | None = None, coef_drift_sd: float = 0.0):
        self.p, self.rng = params, rng
        self.m = {**dict(lot=1.0, resid=1.0, site=1.0, sensor=1.0, offset=0.0), **(multipliers or {})}
        self.shocks = dict(shocks or {}); self.coef_drift_sd = float(coef_drift_sd)

    def stream(self, n_lots: int, name: str = "F") -> tuple[Stream, np.ndarray, list]:
        """Returns (stream, raw sensor quantities N x K in units of their training sd, sensor names)."""
        p, rng, m = self.p, self.rng, self.m
        K = len(p.sensor_names); S = len(p.sites); keys, lot, pos, lead, strikes, maps, raw, parts = [], [], [], [], [], [], [], []
        drift = np.zeros(K); rho_d = 0.98
        L_off = np.linalg.cholesky(p.sensor_lot_offset_corr); off_sd = p.sensor_lot_offset_sd * m["offset"]; sensor_offset = off_sd * (L_off @ rng.normal(0, 1, K))
        for L in range(1, n_lots + 1):
            lot_level = rng.normal(0, p.lot_sd * m["lot"])
            if L > 1:
                sensor_offset = p.sensor_lot_offset_rho * sensor_offset + np.sqrt(1 - p.sensor_lot_offset_rho ** 2) * off_sd * (L_off @ rng.normal(0, 1, K))
            if rng.random() < self.shocks.get("unusual_lot", 0.0):
                lot_level = rng.normal(0, 3 * p.lot_sd * m["lot"])
            shift_at = int(rng.integers(3, p.wafers_per_lot)) if rng.random() < self.shocks.get("mid_lot_shift", 0.0) else None
            fail_at = int(rng.integers(1, p.wafers_per_lot)) if rng.random() < self.shocks.get("failing_sensor", 0.0) else None
            fail_sensor = int(rng.integers(0, K))
            pattern = rng.normal(0, p.site_lot_sd, S); pattern = pattern - pattern.mean()       # this lot's own site pattern p_L(s)
            u = None
            for k in range(1, p.wafers_per_lot + 1):
                if shift_at is not None and k == shift_at:
                    lot_level += rng.normal(0, 2 * p.lot_sd * m["lot"])
                li = float(rng.choice(p.lead_values, p=p.lead_probs)); sv, sp = p.strikes_given_lead[li]; ns = float(rng.choice(sv, p=sp))
                u = rng.normal() if u is None else p.h_rho * u + np.sqrt(1 - p.h_rho ** 2) * rng.normal()            # standardised hidden state, correlated along the lot
                h = u * (p.h_sd_first if k == 1 else p.h_sd_rest) * m["resid"]                                   # H: larger on the first wafer of the lot
                prof = p.profile[min(k, len(p.profile)) - 1]
                wbar = p.const + lot_level + prof + p.lead_coef * (li - p.lead_mean) + p.strike_coef * (ns - p.strike_mean) + h   # Model 1's system
                e = rng.normal(0, p.site_noise * m["site"]); e = e - e.mean()
                y = p.site_gain * wbar + p.site_offset + pattern + e                                              # Model 2: each site given the mean depth
                if self.coef_drift_sd > 0:
                    drift = rho_d * drift + rng.normal(0, self.coef_drift_sd * np.sqrt(1 - rho_d ** 2), K)
                z = (sensor_offset + p.sensor_pos * prof + p.sensor_h * (1 + drift) * h + p.sensor_lead * (li - p.lead_mean) + p.sensor_strike * (ns - p.strike_mean)
                     + rng.multivariate_normal(np.zeros(K), p.sensor_cov * m["sensor"] ** 2))                    # the sensors: S = A_SK K + A_SH H + eps_S
                if fail_at is not None and k >= fail_at:
                    z[fail_sensor] = rng.normal(0, 3)
                keys.append(f"{name}_L{L}_{k:02d}"); lot.append(L); pos.append(k); lead.append(li); strikes.append(ns); maps.append(y); raw.append(z)
                parts.append((lot_level, prof, p.lead_coef * (li - p.lead_mean), p.strike_coef * (ns - p.strike_mean), h))
        st = Stream(keys=keys, lot=np.array(lot), position=np.array(pos), lead_in=np.array(lead), idle_excess_min=np.zeros(len(keys)), n_failed_strikes=np.array(strikes),
                    maps=np.array(maps), sites=list(p.sites), cycles=pd.DataFrame(columns=["key", "cycle"]), xy_mm=p.xy_mm,
                    meta=dict(generator="fitted", n_lots=n_lots, multipliers=dict(m), shocks=dict(self.shocks),
                              level_parts=pd.DataFrame(parts, columns=["lot level", "position profile", "lead-in effect", "failed-strike effect", "hidden state"])))
        return st, np.array(raw), list(p.sensor_names)


def observation_from_fitted(stream: Stream, raw: np.ndarray, names: list, lots: list | None = None):
    """The observation matrix of a fitted-generator stream."""
    from .features import COVARIATES
    cov = np.column_stack([getattr(stream, attr) for attr in COVARIATES.values()]).astype(float)
    O = standardise_causal(np.c_[cov, np.asarray(raw, float)])
    return _structural(stream, O, list(COVARIATES) + list(names), ["covariate"] * cov.shape[1] + ["physics"] * len(names), lots)
