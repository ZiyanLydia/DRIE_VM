"""Train the sampling policy by reinforcement learning (PPO) on synthetic streams, then evaluate it on the real
replay of the training lots.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online import data as D  
from online import policy as PO  
from online import replay as RP  
from online import rlenv as RE  
from online import sim as SM 
from online.session import SessionConfig  
ROOT = Path(__file__).resolve().parents[1]


def make_source(kind: str, lots: int, real_stream=None):
    """The generator fitted to the training lots (online/sim.py)."""
    if kind != "fitted":
        raise SystemExit(f"unknown stream source {kind!r}: the synthetic streams come from the fitted generator")
    params = SM.fit_generator(real_stream)

    def gen_fitted(rng):
        g = SM.FittedGenerator(params, np.random.default_rng(int(rng.integers(0, 2 ** 31 - 1))),
                               multipliers={**{k: float(rng.uniform(0.7, 1.4)) for k in ("lot", "resid", "site", "sensor")}, "offset": float(rng.choice([0.0, 0.0, 0.5]))},
                               shocks=dict(mid_lot_shift=float(rng.choice([0.0, 0.1, 0.3])), failing_sensor=float(rng.choice([0.0, 0.1])), unusual_lot=float(rng.choice([0.0, 0.1, 0.2]))),
                               coef_drift_sd=float(rng.choice([0.0, 0.0, 0.1, 0.2])))
        st, raw, names = g.stream(lots)
        O, cols, groups = SM.observation_from_fitted(st, raw, names)
        return st, O, groups
    return gen_fitted


def reference_stds(real) -> dict:
    """The stds learned on the real training stream with every wafer measured, to hold during RL training."""
    from online import model as M
    from online.session import Session
    O, names, groups = F.observation_matrix(real)
    s = Session(real, O, groups, SessionConfig(delay=1, calibration="none")); pol = PO.MeasureAll()
    while True:
        s.issue(); s.decide(pol.probability(s.info()))
        if not s.next():
            break
    return M.stds_json(s.stds)


class RLPolicy(PO.Policy):
    """The learned policy behind the replay's policy interface (deterministic mean action)."""

    def __init__(self, model, session_getter):
        self.model, self.get = model, session_getter; self.name = "rl (ppo)"

    def probability(self, info):
        obs = RE.belief_summary(self.get())
        a, _ = self.model.predict(obs, deterministic=True)
        return float(np.clip(np.asarray(a).ravel()[0], 0.0, 1.0))


def evaluate_on_real(model, stream, O, groups, cfg: SessionConfig, seeds: int):
    from online.session import Session
    sums = []
    for seed in range(seeds):
        s = Session(stream, O, groups, SessionConfig(**{**cfg.__dict__, "seed": seed})); rows = []
        pol = RLPolicy(model, lambda: s)
        while True:
            s.issue(); s.decide(pol.probability(s.info())); rows.append(s.row())
            if not s.next():
                break
        sums.append(RP.summarise(pd.DataFrame(rows)))
    return pd.DataFrame(sums).mean().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--steps", type=int, default=300_000); ap.add_argument("--lots", type=int, default=7)
    ap.add_argument("--price", type=float, default=0.5); ap.add_argument("--s0", type=float, default=0.2); ap.add_argument("--delay", default="1")
    ap.add_argument("--fn-penalty", type=float, default=0.0); ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--pi-min", type=float, default=0.1, help="the probability of measuring a wafer when the prediction is confident"); ap.add_argument("--calibration", default="aci")
    ap.add_argument("--source", default="fitted", choices=["fitted"]); ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--n-envs", type=int, default=4); ap.add_argument("--ckpt", type=int, default=50_000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-seeds", type=int, default=5); ap.add_argument("--cache", default=str(D.CACHE))
    a = ap.parse_args(argv)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    out = ROOT / "results" / "runs" / a.tag
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten, choose a new --tag")
    out.mkdir(parents=True)
    delay = "random" if a.delay == "random" else int(a.delay)
    real = D.load_stream(Path(a.cache), "training")
    stds = reference_stds(real)
    train_cfg = SessionConfig(delay=delay, pi_min=a.pi_min, calibration=a.calibration, gamma=a.gamma, hold_stds=stds, tol=a.tol)   # held at the values learned on the real stream: re-learning whenever a map returns, in every episode, would make training far slower
    source = make_source(a.source, a.lots, real)
    env = DummyVecEnv([(lambda i=i: RE.SamplingEnv(source, train_cfg, price=a.price, s0=a.s0, fn_penalty=a.fn_penalty, seed=a.seed * 100 + i)) for i in range(a.n_envs)])
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=256, learning_rate=3e-4, gamma=0.99, seed=a.seed, verbose=0, device="cpu")
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=CheckpointCallback(save_freq=max(a.ckpt // a.n_envs, 1), save_path=str(out / "ckpt"), name_prefix="ppo"))
    model.save(out / "ppo_final"); train_s = time.time() - t0
    O, names, groups = F.observation_matrix(real)
    eval_cfg = SessionConfig(delay=delay, pi_min=a.pi_min, calibration=a.calibration, gamma=a.gamma, tol=a.tol)
    rl = evaluate_on_real(model, real, O, groups, eval_cfg, a.eval_seeds); rl["policy"] = "rl (ppo)"
    rows = [rl]
    for pol in PO.standard_set():
        sums = [RP.summarise(RP.replay(real, O, groups, pol, SessionConfig(**{**eval_cfg.__dict__, "seed": s}))) for s in range(a.eval_seeds)]
        rows.append(dict(pd.DataFrame(sums).mean().to_dict(), policy=pol.name))
    summary = pd.DataFrame(rows).sort_values("measured_fraction"); summary.to_csv(out / "real_eval.csv", index=False)
    json.dump(dict(tag=a.tag, date=date.today().isoformat(), steps=a.steps, lots=a.lots, price=a.price, s0=a.s0, fn_penalty=a.fn_penalty, tol=a.tol, delay=a.delay, pi_min=a.pi_min,
                   calibration=a.calibration, gamma=a.gamma, source=a.source, n_envs=a.n_envs, ckpt=a.ckpt, stds=stds, train_seconds=train_s), open(out / "meta.json", "w"), indent=1)
    print(summary[["policy", "measured_fraction", "rmse_site", "rmse_mean", "escape_rate", "cover90_site"]].round(3).to_string(index=False))
    print(f"trained {a.steps} steps in {train_s / 60:.1f} min; written to {out}")


if __name__ == "__main__":
    main()
