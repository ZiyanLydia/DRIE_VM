"""Gymnasium environment for learning the sampling policy: one episode = one stream (synthetic or real); one step =
one wafer. Observation = a belief summary; action = the probability of measuring this wafer (the probability of measuring a wafer when the prediction is confident, pi_min, is applied
by the session); reward = -(squared error of the issued mean-depth prediction, in units of s0^2) - price * measured - fn_penalty * escape.
The error uses the true map, which the environment knows (synthetic streams) or the replay provides (real lots).
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None

from .session import Session, SessionConfig

OBS_NAMES = ("position/10", "lot start", "results back/10", "pending/4", "spend so far", "pred sd of mean depth/0.3", "mean site sd/0.3",
             "multiplier q", "wafers left/10", "lot-level sd/0.3", "P(off by more than the tolerance)")
N_OBS = len(OBS_NAMES)


def belief_summary(s: Session) -> np.ndarray:
    i = s.info(); pred = i["pred"]; b = s.belief
    lot_cols = np.flatnonzero(b.groups == "lot"); cur = int(np.flatnonzero(s.O[s.t][lot_cols] > 0)[0]) if lot_cols.size and (s.O[s.t][lot_cols] > 0).any() else -1
    lot_sd = float(np.sqrt(b.level_cov[1 + lot_cols[cur], 1 + lot_cols[cur]])) if cur >= 0 else 0.0      # the uncertainty of this lot's level (Model 1)
    v = np.array([i["position"] / 10, float(i["lot_start"]), i["n_back"] / 10, i["n_pending"] / 4, i["spend"], pred.mean_depth_sd / 0.3,
                  float(np.mean(pred.sd)) / 0.3, i["q"], (s.n - s.t) / 10, lot_sd / 0.3, i["p_out"]], np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


class SamplingEnv(gym.Env if gym is not None else object):
    metadata = {"render_modes": []}

    def __init__(self, stream_source, cfg: SessionConfig, price: float = 0.5, s0: float = 0.2, fn_penalty: float = 0.0, seed: int = 0):
        """stream_source(rng) -> (stream, O, groups); price = cost of one measurement and fn_penalty = cost of an
        escape (a wafer off by more than cfg.tol that was not measured), both in units of s0^2 of squared error."""
        super().__init__()
        self.source, self.cfg, self.price, self.s0, self.fn_penalty = stream_source, cfg, price, s0, fn_penalty
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(0.0, 1.0, (1,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_OBS,), np.float32)
        self.session = None; self.records = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        stream, O, groups = self.source(self.rng)
        cfg = SessionConfig(**{**self.cfg.__dict__, "seed": int(self.rng.integers(0, 2 ** 31 - 1))})
        self.session = Session(stream, O, groups, cfg); self.records = []
        self.session.issue()
        return belief_summary(self.session), {}

    def step(self, action):
        s = self.session; pi = float(np.clip(np.asarray(action).ravel()[0], 0.0, 1.0))
        measured = s.decide(pi); L = s.last
        err2 = (L["mean_err"] / self.s0) ** 2 if L["lab"] else 0.0
        reward = -float(err2) - self.price * float(measured) - self.fn_penalty * float(L["escape"])
        self.records.append(dict(s.row(), reward=reward))
        done = not s.next()
        if done:
            return np.zeros(N_OBS, np.float32), reward, True, False, {}
        s.issue()
        return belief_summary(s), reward, False, False, {}


def run_episode(env: "SamplingEnv", act_fn, seed: int = 0) -> list:
    """act_fn(obs, state) -> (action, state); returns the per-wafer records with rewards."""
    obs, _ = env.reset(seed=seed); state, done = None, False
    while not done:
        a, state = act_fn(obs, state); obs, _, term, trunc, _ = env.step(a); done = term or trunc
    return env.records
