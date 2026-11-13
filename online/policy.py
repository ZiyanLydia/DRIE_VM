"""Sampling policies: after wafer n's run, the probability of sending it to metrology (89 sites). """
from __future__ import annotations

import math

import numpy as np


class Policy:
    name = "policy"

    def probability(self, info: dict) -> float:
        raise NotImplementedError


class MeasureAll(Policy):
    name = "measure all"

    def probability(self, info):
        return 1.0


class MeasureNone(Policy):
    name = "measure none (only the random measurements of confident wafers)"

    def probability(self, info):
        return 0.0


class EveryN(Policy):
    def __init__(self, n: int):
        self.n = n; self.name = f"every {n}th wafer"

    def probability(self, info):
        return 1.0 if info["t"] % self.n == 0 else 0.0


class FirstOfLotThenEveryN(Policy):
    def __init__(self, n: int):
        self.n = n; self.name = f"first of lot, then every {n}th"

    def probability(self, info):
        return 1.0 if (info["lot_start"] or info["position"] % self.n == 1) else 0.0


class RandomRate(Policy):
    def __init__(self, rate: float):
        self.rate = rate; self.name = f"random, rate {rate:g}"

    def probability(self, info):
        return float(self.rate)


class SigmaThreshold(Policy):
    """Measure when the issued uncertainty of the mean depth (q * sd) exceeds a threshold: uncertainty sampling as in
    Kurz, De Luca & Pilz, "A Sampling Decision System for Virtual Metrology in Semiconductor Manufacturing", IEEE Trans.
    Automation Science and Engineering 12(1), 2015."""

    def __init__(self, threshold: float):
        self.threshold = threshold; self.name = f"sigma threshold {threshold:g} um"

    def probability(self, info):
        return 1.0 if info["q"] * info["pred"].mean_depth_sd > self.threshold else 0.0


def standard_set() -> list:
    return [MeasureAll(), MeasureNone(), EveryN(2), EveryN(3), EveryN(5), FirstOfLotThenEveryN(3), FirstOfLotThenEveryN(5),
            RandomRate(0.5), RandomRate(0.33), RandomRate(0.2), SigmaThreshold(0.12), SigmaThreshold(0.15), SigmaThreshold(0.2)]

# value of information
def _cov_after(P: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Posterior covariance after observing H x + noise(R): it does not depend on the observed values."""
    S = H @ P @ H.T + R; K = np.linalg.solve(S, H @ P).T
    return P - K @ S @ K.T


class VoIPlanner(Policy):
    """Myopic value-of-information planner. Measuring wafer t cannot change the belief's mean in a way known in
    advance, but it changes the belief's covariance in a way that IS known in advance (the Kalman covariance update
    does not depend on the measured values). """

    def __init__(self, price: float, fn_penalty: float = 0.0, name: str | None = None):
        self.price, self.fn_penalty = float(price), float(fn_penalty)
        self.name = name or (f"voi planner, price {price:g}" + (f", fn penalty {fn_penalty:g}" if fn_penalty else ""))

    @staticmethod
    def _expected_input(O: np.ndarray, groups: np.ndarray, u: int) -> np.ndarray:
        o = np.zeros(O.shape[1]); known = np.isin(groups, ["position", "lot"]); o[known] = O[u][known]
        return o

    def gain(self, info: dict) -> float:
        s = info["session"]; b = s.belief; t = s.t; O, groups, st = s.O, b.groups, s.stream
        P = b.level_cov; R = np.array([[b.level_noise]])
        for _, j in s.pending:
            P = _cov_after(P, b.level_row(O[j]), R)
        P_plus = _cov_after(P, b.level_row(O[t]), R)
        D = s.cfg.delay_max / 2 if s.cfg.delay == "random" else s.cfg.delay
        first = t + 1 + int(round(D)); lot = st.lot[t]
        rest = [u for u in range(first, st.n) if st.lot[u] == lot]
        later = [u for u in range(first, st.n) if st.lot[u] != lot]
        nxt = [u for u in later if st.lot[u] == st.lot[later[0]]] if later else []                        # the whole next lot
        if not rest and not nxt:
            return 0.0
        dP = P - P_plus; wsl = slice(1, 1 + len(groups)); sensor = np.isin(groups, ["sensor", "process", "oes", "lead_in"]) & b.active
        tr_sensor = float(np.trace(dP[wsl, wsl][np.ix_(sensor, sensor)]))
        total = 0.0
        for u in rest + nxt:
            H = b.level_row(self._expected_input(O, groups, u)); total += float(np.mean(np.einsum("ij,jk,ik->i", H, dP, H))) + tr_sensor
        return total

    def probability(self, info):
        """Measure when the information gain for the coming wafers plus the expected false-negative cost of skipping
        this wafer (penalty x P(this wafer is off by more than the tolerance)) exceeds the price of a measurement."""
        return 1.0 if self.gain(info) + self.fn_penalty * info["p_out"] >= self.price else 0.0


class DPPlanner(Policy):
    """Receding-horizon dynamic programming over measurement schedules, on the realised cost. The delay is its expected value (half the maximum for random delays); 
    future wafers' sensor and setting inputs are unknown and enter at their standardised mean 0, with their uncertainty added to
    the variance as the trace of the corresponding weight covariance (unit-variance inputs); the planning ignores
    the random audits of confident wafers."""

    UNKNOWN_GROUPS_EXCLUDED = ("position", "lot")     # known in advance: the schedule; everything else is unknown before the run

    def __init__(self, price: float, fn_penalty: float = 0.0, window: int = 8, name: str | None = None):
        self.price, self.fn_penalty, self.window = float(price), float(fn_penalty), int(window)
        self.name = name or (f"dp, price {price:g}" + (f", penalty {fn_penalty:g}" if fn_penalty else ", no penalty"))

    def _setup(self, s):
        b = s.belief; O, groups, st, t = s.O, b.groups, s.stream, s.t
        lot = st.lot[t]; later = [u for u in range(t + 1, st.n) if st.lot[u] != lot]
        nxt_lot = st.lot[later[0]] if later else None
        horizon = [u for u in range(t, st.n) if st.lot[u] == lot or st.lot[u] == nxt_lot]
        known = np.isin(groups, self.UNKNOWN_GROUPS_EXCLUDED)
        unknown = (~known) & b.active
        H, hbar = {}, {}
        for u in horizon:
            o = O[u] if u == t else np.where(known, O[u], 0.0)                     # wafer t has run: its inputs are known
            H[u] = b.level_row(o); hbar[u] = H[u][0]
        for _, j in s.pending:
            H[j] = b.level_row(O[j])
        D = s.cfg.delay_max / 2 if s.cfg.delay == "random" else s.cfg.delay
        return dict(b=b, R=np.array([[b.level_noise]]), horizon=horizon, H=H, hbar=hbar, rbar=b.level_noise, unknown_idx=np.flatnonzero(unknown) + 1, D=int(round(D)),
                    q=float(s.cov.multiplier()), tol=float(s.cfg.tol), t=t)

    def _var(self, c, P, u):
        hb = c["hbar"][u]; v = float(hb @ P @ hb) + c["rbar"]
        if u != c["t"] and len(c["unknown_idx"]):
            iu = c["unknown_idx"]; v += float(np.trace(P[np.ix_(iu, iu)]))       # inputs not yet observed, unit variance
        return max(v, 1e-12)

    def _step_cost(self, c, P, u, a):
        sd = c["q"] * np.sqrt(self._var(c, P, u)); p_out = math.erfc(c["tol"] / (math.sqrt(2.0) * sd))
        return sd ** 2 + (self.price if a else self.fn_penalty * p_out), p_out

    def _arrive(self, c, P, pending, u):
        """Apply the maps whose arrival time has come by wafer u."""
        keep = []
        for arr, j in pending:
            if arr <= u:
                P = _cov_after(P, c["H"][j], c["R"])
            else:
                keep.append((arr, j))
        return P, keep

    def _rollout(self, c, P, pending, k):
        """Complete the horizon from position k with the base rule; returns the cost."""
        total = 0.0
        for u in c["horizon"][k:]:
            P, pending = self._arrive(c, P, pending, u)
            _, p_out = self._step_cost(c, P, u, 0)
            a = 1 if self.fn_penalty * p_out > self.price else 0
            cost, _ = self._step_cost(c, P, u, a); total += cost
            if a:
                pending = pending + [(u + 1 + c["D"], u)]
        return total

    def _search(self, c, P, pending, k):
        """The smallest expected cost from horizon position k: exact over the window, rollout after it."""
        hz = c["horizon"]
        if k >= len(hz):
            return 0.0
        if k >= self.window:
            return self._rollout(c, P, pending, k)
        u = hz[k]; P, pending = self._arrive(c, P, pending, u)
        best = np.inf
        for a in (0, 1):
            cost, _ = self._step_cost(c, P, u, a)
            nxt = pending + [(u + 1 + c["D"], u)] if a else pending
            best = min(best, cost + self._search(c, P, nxt, k + 1))
        return best

    def values(self, info) -> tuple[float, float]:
        """Expected cost over the horizon of skipping and of measuring the current wafer."""
        s = info["session"]; c = self._setup(s); c["q"] = float(info["q"]); P0 = s.belief.level_cov; pending = [(arr, j) for arr, j in s.pending]   # the multiplier the wafer was issued with
        u = c["horizon"][0]; P, pending = self._arrive(c, P0, pending, u)
        out = []
        for a in (0, 1):
            cost, _ = self._step_cost(c, P, u, a)
            nxt = pending + [(u + 1 + c["D"], u)] if a else pending
            out.append(cost + self._search(c, P, nxt, 1))
        return out[0], out[1]

    def probability(self, info):
        skip, measure = self.values(info)
        return 1.0 if measure < skip else 0.0


class EscapeRisk(Policy):
    """Measure when the belief's probability that this wafer is off by more than the tolerance exceeds a threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold; self.name = f"escape risk > {threshold:g}"

    def probability(self, info):
        return 1.0 if info["p_out"] > self.threshold else 0.0


def planner_set(prices=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2), fn_penalty: float = 0.0) -> list:
    return [VoIPlanner(p, fn_penalty) for p in prices]
