"""The belief: the prediction layer, two Bayesian linear models in the notation of Lang et al., "Understanding and
Improving Virtual Metrology Systems Using Bayesian Methods", IEEE TSM 35(3), 2022 (the paper,
Section 3.2). First the mean depth, then each site given the mean depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

LEVEL_PRIOR = (43.6, 1.0)          # the weight on the constant in Model 1: mean and std (um)
Z90 = 1.6449
START_GROUP = {"physics": 0.15, "covariate": 0.1, "position": 0.3, "all": 0.03, "fpca": 0.03, "sensor": 0.1, "lead_in": 0.1}
START_SITE = {"const": 3.0, "covariate": 0.02, "position": 0.05, "lot": 0.05, "lead_in": 0.02}
START = dict(Wbar=0.3, new_lot=0.3, gain=0.3, site_noise=0.15)
K_GROUPS = ("covariate", "lead_in", "position", "lot")   # the known chamber state K (with the constant); every other group is a sensor
BOUNDS = (1e-3, 50.0)              # safety bounds on every std (um)
HYPERPRIOR_SD = 2.0
MAXITER = 80                       # Nelder-Mead iterations per re-estimate, warm-started from the last values
BATCH_MAXITER = 2000               # a batch fit starts cold: run the search to convergence
NOISE_GRID = np.exp(np.linspace(np.log(0.01), np.log(2.0), 80))


@dataclass
class Prediction:
    mean: np.ndarray      # predicted depth at every site
    sd: np.ndarray        # its predictive standard deviation
    mean_depth: float     # predicted mean depth (Model 1)
    mean_depth_sd: float


def start_stds(groups) -> dict:
    """Every std before any map: Model 1 (Wbar, new_lot, std:<group>), Model 2 (gain, site:const, site:<group>,
    site_noise)."""
    s = dict(START)
    for g in dict.fromkeys(np.asarray(groups).tolist()):
        if g != "lot":
            s[f"std:{g}"] = START_GROUP.get(g, 0.1)
        if g in K_GROUPS:
            s[f"site:{g}"] = START_SITE.get(g, 0.02)
    s["site:const"] = START_SITE["const"]
    return s


def stds_json(stds: dict) -> dict:
    """The stds as plain numbers and lists (for json; Session(hold_stds=...) accepts them back)."""
    return {k: (np.asarray(v, float).tolist() if np.ndim(v) else float(v)) for k, v in stds.items()}


def design(o) -> np.ndarray:
    """x = (1, o): the constant (the first entry of K) in front of the observation vector."""
    o = np.atleast_2d(np.asarray(o, float))
    return np.c_[np.ones(len(o)), o]


# Model 1: the mean depth
def m1_prior(groups, stds, active=None, level=LEVEL_PRIOR):
    groups = np.asarray(groups); act = np.ones(len(groups), bool) if active is None else np.asarray(active, bool)
    sd = np.array([stds["new_lot"] if g == "lot" else stds[f"std:{g}"] for g in groups]) * act
    return np.r_[level[0], np.zeros(len(groups))], np.r_[level[1], sd]


def m1_posterior(X, wbar, m0, s0, sigma):
    """Exact posterior of A_M (Bayesian linear regression; prior std 0 keeps a coefficient at its prior mean)."""
    keep = s0 > 0; Xk = X[:, keep]; A = np.diag(1.0 / s0[keep] ** 2) + Xk.T @ Xk / sigma ** 2
    Pk = np.linalg.inv(A); Pk = 0.5 * (Pk + Pk.T); mk = Pk @ (m0[keep] / s0[keep] ** 2 + Xk.T @ wbar / sigma ** 2)
    m = m0.copy(); m[keep] = mk; P = np.zeros((len(m0), len(m0))); P[np.ix_(keep, keep)] = Pk
    return m, P


def m1_log_marginal(X, wbar, m0, s0, sigma) -> float:
    K = (X * s0 ** 2) @ X.T + sigma ** 2 * np.eye(len(wbar)); r = wbar - X @ m0
    L = np.linalg.cholesky(K); a = np.linalg.solve(L, r)
    return float(-0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(r) * np.log(2 * np.pi))


def m1_keys(stds, groups, n_lots_done, active=None) -> list:
    groups = np.asarray(groups); act = np.ones(len(groups), bool) if active is None else np.asarray(active, bool)
    present = {g for g, a in zip(groups, act) if a}
    keys = ["Wbar"]
    if n_lots_done >= 2:
        keys += [k for k in stds if k.startswith("std:") and k[4:] in present] + (["new_lot"] if "lot" in present else [])
    return keys


# Model 2: each site given the mean depth
def m2_prior_sd(groups, stds, active=None) -> np.ndarray:
    """Prior stds of one site's coefficients on (Wbar, 1, o): its gain, its offset, its weight on each input. The
    sensors' weights have prior std 0, i.e. they are fixed at 0 and z = (Wbar, K) (the columns are kept so that every
    index into A_Z(s) is the same for every input set)."""
    groups = np.asarray(groups); act = np.ones(len(groups), bool) if active is None else np.asarray(active, bool)
    return np.r_[stds["gain"], stds["site:const"], np.array([stds[f"site:{g}"] if g in K_GROUPS else 0.0 for g in groups]) * act]


def m2_design(X, wbar) -> np.ndarray:
    return np.c_[np.asarray(wbar, float), X]


def m2_keys(stds, groups, n_lots_done, active=None) -> list:
    groups = np.asarray(groups); act = np.ones(len(groups), bool) if active is None else np.asarray(active, bool)
    present = {g for g, a in zip(groups, act) if a}
    keys = ["gain", "site:const"]
    if n_lots_done >= 1:
        keys += [f"site:{g}" for g in present if g in K_GROUPS and g != "lot"]
    if n_lots_done >= 2 and "lot" in present:
        keys.append("site:lot")
    return keys


class ShapeBasis:
    """For Model 2's shared design Z (n x k) and prior stds d (k): D^1/2 Z'Z D^1/2 = U diag(lam) U'. The target is
    each map minus its mean depth (the gain's prior mean 1 taken out), so the prior mean of every coefficient is 0."""

    def __init__(self, Z, d):
        self.d = np.asarray(d, float); Zd = Z * self.d
        lam, U = np.linalg.eigh(Zd.T @ Zd); self.lam = np.clip(lam, 0.0, None); self.U = U; self.Zd = Zd; self.n = len(Z)

    def stats(self, R):
        return (self.Zd.T @ R).T @ self.U, (R ** 2).sum(0)

    def loglik(self, c, rr, noise):
        e2 = np.asarray(noise, float) ** 2
        quad = rr / e2 - (c ** 2 / (e2[:, None] * (e2[:, None] + self.lam[None, :]))).sum(1)
        logdet = self.n * np.log(e2) + np.log1p(self.lam[None, :] / e2[:, None]).sum(1)
        return -0.5 * (quad + logdet + self.n * np.log(2 * np.pi))

    def best_noise(self, c, rr):
        """Each site's noise std maximising its own marginal likelihood (grid, then a parabola)."""
        S = len(rr); ll = np.stack([self.loglik(c, rr, np.full(S, e)) for e in NOISE_GRID], 1)
        j = np.clip(ll.argmax(1), 1, len(NOISE_GRID) - 2); x = np.log(NOISE_GRID)
        y0, y1, y2 = ll[np.arange(S), j - 1], ll[np.arange(S), j], ll[np.arange(S), j + 1]
        den = y0 - 2 * y1 + y2; shift = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
        noise = np.exp(x[j] + np.clip(shift, -1, 1) * (x[1] - x[0]))
        return noise, float(self.loglik(c, rr, noise).sum())


# the belief
class Belief:
    def __init__(self, groups, n_sites: int, stds: dict, active=None, level=LEVEL_PRIOR):
        self.groups = np.asarray(groups); self.S = n_sites; self.stds = dict(stds); self.level = level
        self.active = np.ones(len(self.groups), bool) if active is None else np.asarray(active, bool)
        self.P = len(self.groups)

    def fit(self, pairs):
        """Both posteriors from the returned maps [(o, y, None), ...] (order-free)."""
        m0, s0 = m1_prior(self.groups, self.stds, self.active, self.level); self.dz = m2_prior_sd(self.groups, self.stds, self.active)
        self.noise = np.asarray(self.stds.get("site_noise_sites", np.full(self.S, self.stds["site_noise"])), float)
        full = [(o, y) for o, y, sites in pairs if sites is None]
        if not full:
            self.a_mean, self.a_cov, self.basis = m0, np.diag(s0 ** 2), None
            return self
        X = design([o for o, y in full]); Y = np.array([y for o, y in full]); wbar = Y.mean(1)
        self.a_mean, self.a_cov = m1_posterior(X, wbar, m0, s0, self.stds["Wbar"])
        self.basis = ShapeBasis(m2_design(X, wbar), self.dz); self.c, _ = self.basis.stats(Y - wbar[:, None])
        return self

    # Model 1, also the interface of the planners (online/policy.py) and the RL observation (online/rlenv.py)
    @property
    def level_cov(self) -> np.ndarray:
        return self.a_cov

    @property
    def level_noise(self) -> float:
        """sigma_e^2."""
        return float(self.stds["Wbar"] ** 2)

    def level_row(self, o) -> np.ndarray:
        return design(o)

    def predict_level(self, o):
        x = design(o)[0]
        return float(x @ self.a_mean), float(x @ self.a_cov @ x + self.stds["Wbar"] ** 2)

    # Model 2
    def _shape(self, o, m):
        z = np.r_[m, design(o)[0]]
        if self.basis is None:
            return np.zeros(self.S), np.full(self.S, float((z * self.dz) @ (z * self.dz)))
        zt = self.basis.U.T @ (z * self.dz); e2 = self.noise ** 2; den = e2[:, None] + self.basis.lam[None, :]
        return (self.c / den) @ zt, ((zt ** 2)[None, :] * e2[:, None] / den).sum(1)

    def site_gain(self):
        """Posterior mean and variance of every site's gain on the mean depth."""
        if self.basis is None:
            return np.ones(self.S), np.full(self.S, self.dz[0] ** 2)
        w0 = self.dz[0] * self.basis.U[0, :]; e2 = self.noise ** 2; den = e2[:, None] + self.basis.lam[None, :]
        return 1.0 + (self.c / den) @ w0, ((w0 ** 2)[None, :] * e2[:, None] / den).sum(1)

    def site_offset(self):
        """Posterior mean of every site's offset (its weight on the constant in z)."""
        if self.basis is None:
            return np.zeros(self.S)
        w1 = self.dz[1] * self.basis.U[1, :]; e2 = self.noise ** 2; den = e2[:, None] + self.basis.lam[None, :]
        return (self.c / den) @ w1

    def predict(self, o) -> Prediction:
        m, v = self.predict_level(o); dm, dv = self._shape(o, m); g, gv = self.site_gain()
        return Prediction(m + dm, np.sqrt(dv + (g ** 2 + gv) * v + self.noise ** 2), m, float(np.sqrt(v)))

    def log_predictive(self, o, y) -> float:
        """Log density of a map under the joint prediction: Cov = diag(own parts) + v g g'."""
        m, v = self.predict_level(o); dm, dv = self._shape(o, m); g, gv = self.site_gain()
        diag = dv + gv * v + self.noise ** 2; r = np.asarray(y, float) - (m + dm); w = r / diag; gw = g / diag; s1 = float(g @ gw)
        quad = (r * w).sum() - v * float(r @ gw) ** 2 / (1 + v * s1)
        return float(-0.5 * (quad + np.log(diag).sum() + np.log1p(v * s1) + len(r) * np.log(2 * np.pi)))


def learn_stds(groups, pairs, n_lots_done: int, start: dict, active=None, maxiter: int = MAXITER, level=LEVEL_PRIOR) -> dict:
    """Model 1's stds on the maps' mean depths, Model 2's on the maps minus their mean depths (the two likelihoods are
    separate), each by its marginal likelihood plus the weak log-normal prior around the starting values."""
    stds = dict(start); first = start_stds(groups)
    full = [(o, y) for o, y, sites in pairs if sites is None]
    if len(full) < 3:
        return stds
    X = design([o for o, y in full]); Y = np.array([y for o, y in full]); wbar = Y.mean(1); R = Y - wbar[:, None]
    lo, hi = np.log(BOUNDS[0]), np.log(BOUNDS[1])

    def search(keys, objective):
        """Nelder-Mead on the log stds, warm-started from the current values."""
        centre = np.log([first[k] for k in keys])

        def f(x):
            if (x < lo).any() or (x > hi).any():
                return 1e12
            s = dict(stds); s.update({k: float(np.exp(v)) for k, v in zip(keys, x)})
            try:
                return -objective(s) + 0.5 * float(np.sum(((x - centre) / HYPERPRIOR_SD) ** 2))
            except np.linalg.LinAlgError:
                return 1e12
        res = minimize(f, np.log([stds[k] for k in keys]), method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=0.02, fatol=0.05))
        stds.update({k: float(np.exp(v)) for k, v in zip(keys, res.x)})

    search(m1_keys(stds, groups, n_lots_done, active), lambda s: m1_log_marginal(X, wbar, *m1_prior(groups, s, active, level), s["Wbar"]))
    Z = m2_design(X, wbar)

    def m2_objective(s):
        b = ShapeBasis(Z, m2_prior_sd(groups, s, active)); c, rr = b.stats(R)
        return b.best_noise(c, rr)[1]
    search(m2_keys(stds, groups, n_lots_done, active), m2_objective)
    b = ShapeBasis(Z, m2_prior_sd(groups, stds, active)); c, rr = b.stats(R)
    noise, _ = b.best_noise(c, rr); stds["site_noise_sites"] = noise; stds["site_noise"] = float(np.sqrt(np.mean(noise ** 2)))
    return stds
