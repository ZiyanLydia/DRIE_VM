"""RL convergence and checkpoint choice (not in the paper).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online import data as D  # noqa: E402
from online import features as F  # noqa: E402
from online import rlenv as RE  # noqa: E402
from online.session import SessionConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_rl import evaluate_on_real, make_source  # noqa: E402

LAST = 5


def verdict(g: pd.DataFrame, episodes: int) -> dict:
    g = g.sort_values("steps")
    if len(g) < 2 * LAST:
        return dict(converged=False, reason=f"fewer than {2 * LAST} checkpoints", chosen_steps=int(g.steps.iloc[-1]))
    last, prev = g.iloc[-LAST:], g.iloc[-2 * LAST:-LAST]
    diff = float(last.synthetic_reward.mean() - prev.synthetic_reward.mean())
    se = float(np.sqrt((last.synthetic_reward_sd ** 2).mean() / episodes / LAST + (prev.synthetic_reward_sd ** 2).mean() / episodes / LAST))
    chosen = last.sort_values(["synthetic_reward", "steps"]).iloc[-1]
    return dict(converged=bool(abs(diff) < 2 * se), diff_last5_minus_prev5=diff, standard_error=se, chosen_steps=int(chosen.steps),
                chosen_synthetic_reward=float(chosen.synthetic_reward), chosen_real_rmse_site=float(chosen.real_rmse_site), chosen_real_measured=float(chosen.real_measured),
                chosen_real_escape_rate=float(chosen.real_escape_rate))


def score_run(run: str, episodes: int, eval_seeds: int, cache: str) -> list:
    """Every checkpoint of one run: the mean reward on the fixed synthetic episodes and the real replay."""
    from stable_baselines3 import PPO
    real = D.load_stream(Path(cache), "training"); O, names, groups = F.observation_matrix(real)
    d = ROOT / "results" / "runs" / run; meta = json.load(open(d / "meta.json"))
    delay = "random" if meta["delay"] == "random" else int(meta["delay"]); gamma = meta.get("gamma", 0.2)
    train_cfg = SessionConfig(delay=delay, pi_min=meta["pi_min"], calibration=meta["calibration"], gamma=gamma, hold_stds=meta["stds"], tol=meta["tol"])
    eval_cfg = SessionConfig(delay=delay, pi_min=meta["pi_min"], calibration=meta["calibration"], gamma=gamma, tol=meta["tol"])
    source = make_source(meta["source"], meta["lots"], real)
    ckpts = sorted(d.glob("ckpt/ppo_*_steps.zip"), key=lambda p: int(re.findall(r"(\d+)_steps", p.name)[0]))
    if (d / "ppo_final.zip").exists():
        ckpts.append(d / "ppo_final.zip")
    rows = []
    for ck in ckpts:
        steps = meta["steps"] if ck.name == "ppo_final.zip" else int(re.findall(r"(\d+)_steps", ck.name)[0])
        model = PPO.load(ck, device="cpu")
        env = RE.SamplingEnv(source, train_cfg, price=meta["price"], s0=meta["s0"], fn_penalty=meta.get("fn_penalty", 0.0), seed=12345)
        rewards = []
        for ep in range(episodes):
            recs = RE.run_episode(env, lambda o, s: (model.predict(o, deterministic=True)[0], s), seed=1000 + ep)
            rewards.append(sum(r["reward"] for r in recs))
        ev = evaluate_on_real(model, real, O, groups, eval_cfg, eval_seeds)
        rows.append(dict(run=run, price=meta["price"], fn_penalty=meta.get("fn_penalty", 0.0), steps=steps, checkpoint=str(ck.relative_to(ROOT)),
                         synthetic_reward=float(np.mean(rewards)), synthetic_reward_sd=float(np.std(rewards, ddof=1)),
                         real_rmse_site=ev["rmse_site"], real_measured=ev["measured_fraction"], real_escape_rate=ev["escape_rate"]))
        print(run, steps, round(float(np.mean(rewards)), 2), round(ev["rmse_site"], 3), round(ev["measured_fraction"], 2), round(ev["escape_rate"], 3), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--eval-seeds", type=int, default=3); ap.add_argument("--cache", default=str(D.CACHE))
    ap.add_argument("--jobs", type=int, default=1, help="runs scored in parallel")
    a = ap.parse_args(argv)
    from joblib import Parallel, delayed
    rows = [r for rs in Parallel(n_jobs=a.jobs)(delayed(score_run)(run, a.episodes, a.eval_seeds, a.cache) for run in a.runs) for r in rs]
    df = pd.DataFrame(rows); out = ROOT / "results" / "runs" / a.out; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "convergence.csv", index=False)
    verdicts = {run: verdict(g, a.episodes) for run, g in df.groupby("run")}
    json.dump(verdicts, open(out / "chosen.json", "w"), indent=1)
    for run, v in verdicts.items():
        print(f"{run}: {'converged' if v['converged'] else 'NOT converged'}; chosen checkpoint at {v['chosen_steps']} steps" + (f" (last five minus previous five: {v['diff_last5_minus_prev5']:+.2f}, standard error {v['standard_error']:.2f})" if "standard_error" in v else f" ({v['reason']})"))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for run, g in df.groupby("run"):
        g = g.sort_values("steps"); lab = f"price {g.price.iloc[0]:g}, penalty {g.fn_penalty.iloc[0]:g}"; v = verdicts[run]
        ax[0].errorbar(g.steps / 1000, g.synthetic_reward, yerr=g.synthetic_reward_sd / np.sqrt(a.episodes), fmt="-o", ms=3, capsize=2, label=lab)
        ax[1].plot(g.steps / 1000, g.real_rmse_site, "-o", ms=3, label=lab); ax[2].plot(g.steps / 1000, g.real_measured, "-o", ms=3, label=lab)
        for k, col in enumerate(("synthetic_reward", "real_rmse_site", "real_measured")):
            ax[k].plot(v["chosen_steps"] / 1000, float(g[g.steps == v["chosen_steps"]][col].iloc[0]), "k*", ms=11)
    ax[0].set_ylabel("episode reward on fixed synthetic episodes (mean, standard error)"); ax[1].set_ylabel("error per site on the real replay (µm)"); ax[2].set_ylabel("fraction measured on the real replay")
    for x in ax:
        x.set_xlabel("training steps (thousands)"); x.grid(alpha=.3); x.legend(fontsize=8)
    fig.suptitle("PPO checkpoints; star = the checkpoint chosen on synthetic episodes", fontsize=10); fig.tight_layout(); fig.savefig(out / "convergence.png", dpi=200)
    print("written to", out)


if __name__ == "__main__":
    main()
