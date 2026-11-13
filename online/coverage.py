"""The coverage layer"""

from __future__ import annotations

import numpy as np


class NoCalibration:
    name = "none"

    def multiplier(self) -> float:
        return 1.0

    def state(self):
        return None

    def tick(self) -> None:
        pass

    def feedback(self, miss: float, pi: float, score: float | None = None, state=None) -> None:
        pass


class ACI:
    """Adaptive conformal inference on the multiplier, in the quantile-tracking form (Angelopoulos et al. 2023; origin
    Gibbs & Candes 2021), with delayed feedback observed only on measured wafers. """
    name = "aci_fixed"

    def __init__(self, alpha: float = 0.1, gamma: float = 0.1, q0: float = 1.0, q_min: float = 0.5, q_max: float = 10.0):
        self.alpha, self.gamma, self.q, self.q_min, self.q_max = alpha, gamma, q0, q_min, q_max
        self.history = []

    def multiplier(self) -> float:
        return float(self.q)

    def state(self):
        return float(self.q)

    def tick(self) -> None:
        self.q = float(np.clip(self.q - self.gamma * self.alpha, self.q_min, self.q_max))

    def feedback(self, miss: float, pi: float, score: float | None = None, state=None) -> None:
        if miss:
            self.q = float(np.clip(self.q + self.gamma * miss / pi, self.q_min, self.q_max))
        self.history.append(dict(miss=miss, pi=pi, q=self.q))


class AggregatedACI:
    """Several ACI experts with different step sizes run side by side (the adaptive-step form of Gibbs & Candes
    2022). The issued multiplier is their weighted average. """
    name = "aci"

    def __init__(self, alpha: float = 0.1, gammas=(0.01, 0.02, 0.05, 0.1, 0.2), q0: float = 1.0, q_min: float = 0.5, q_max: float = 10.0, eta: float = 0.5, share: float = 0.01):
        self.alpha, self.gammas, self.eta, self.share = alpha, tuple(gammas), float(eta), float(share)
        self.experts = [ACI(alpha, g, q0, q_min, q_max) for g in self.gammas]
        self.w = np.ones(len(self.experts)) / len(self.experts)
        self.history = []

    def multiplier(self) -> float:
        return float(np.dot(self.w, [e.q for e in self.experts]))

    def state(self):
        return tuple(e.q for e in self.experts)

    def tick(self) -> None:
        for e in self.experts:
            e.tick()

    def feedback(self, miss: float, pi: float, score: float | None = None, state=None) -> None:
        for e in self.experts:
            e.feedback(miss, pi)
        if score is not None and state is not None and np.all(np.isfinite(score)):
            q_issued = np.asarray(state, float)[:, None]; sc = np.atleast_1d(np.asarray(score, float))[None, :]; a = self.alpha
            loss = np.where(sc > q_issued, (1 - a) * (sc - q_issued), a * (q_issued - sc)).mean(1) / pi
            self.w = self.w * np.exp(-self.eta * loss); self.w = self.w / self.w.sum()
            self.w = (1 - self.share) * self.w + self.share / len(self.w)
        self.history.append(dict(miss=miss, pi=pi, q=self.multiplier(), weights=self.w.copy()))


def make(kind: str, alpha: float = 0.1, gamma: float = 0.1, q_min: float = 0.5):
    return {"none": NoCalibration, "aci": lambda: AggregatedACI(alpha, q_min=q_min), "aci_fixed": lambda: ACI(alpha, gamma, q_min=q_min)}[kind]()
