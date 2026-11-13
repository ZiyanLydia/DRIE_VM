"""The paper's Table 1, Table 2 and Figure 2, assembled from the run folders in results/runs (no reruns).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online.model import Z90  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "runs"                 # the run folders the tables and the figure are built from
BLUE, GREY = "#2A78D6", "#7F7F7F"

# Table 1: the input sets of the prediction run, in the paper's order and wording
INPUT_SETS = {"maps_only": "none (past measurements only)", "no_schedule": "K without ids + physical features", "schedule_only": "K only",
              "all_features": "K + all 177 sensor features", "fpca": "K + functional embedding", "physics": "K + selected physical features"}

# Table 2: the cost unit and the three price/penalty settings; an error of r_0 = 0.2 um costs 1
R0SQ = 0.04
SETTINGS = (("2/0", 2.0, 0.0), ("2/4", 2.0, 4.0), ("0.5/4", 0.5, 4.0))
# the policies of Table 2: RL, DP and the myopic planner for each setting they were built for (the planners' price and penalty
# in um^2 in the run names, i.e. times r_0^2), one member of each simple rule
POLICY_ROWS = {"rl (tol0.15_p2_fn0)": "RL (PPO), 2/0", "rl (tol0.15_p2_fn4)": "RL (PPO), 2/4", "rl (tol0.15_p0.5_fn4)": "RL (PPO), 0.5/4",
               "dp, price 0.08, no penalty": "DP, 2/0", "dp, price 0.08, penalty 0.16": "DP, 2/4", "dp, price 0.02, penalty 0.16": "DP, 0.5/4",
               "voi planner, price 0.08": "myopic planner, 2/0", "voi planner, price 0.08, fn penalty 0.16": "myopic planner, 2/4", "voi planner, price 0.02, fn penalty 0.16": "myopic planner, 0.5/4",
               "escape risk > 0.2": "risk threshold, θ = 0.2", "sigma threshold 0.2 um": "uncertainty threshold, u = 0.2", "every 3th wafer": "fixed schedule, every 3rd",
               "random, rate 0.5": "random schedule, 1 in 2", "measure all": "measure all"}


def table1(pred_run: str, gpr_run: str) -> pd.DataFrame:
    """Per input set and delay: per-site and mean-depth RMSE, and the coverage of the calibrated 90% intervals (mean depth under q,
    sites under q^s) on the testing lots, mean over the seeds of the delay draw; the Gaussian process with its own 90% intervals."""
    d = pd.read_csv(R / pred_run / "prediction.csv"); d["delay"] = d.delay.astype(str)
    rows = []
    for key, label in INPUT_SETS.items():
        r = {"features": label}
        for delay, name in (("0", "no delay"), ("random", "random delay")):
            x = d[(d.input_set == key) & (d.delay == delay)].iloc[0]
            r.update({f"{name}: RMSE site": x.test_rmse_site, f"{name}: RMSE mean": x.test_rmse_mean,
                      f"{name}: coverage mean": x.test_cover90_mean, f"{name}: coverage sites": x.test_cover90_site_qs})
        rows.append(r)
    g = pd.read_csv(R / gpr_run / "gpr.csv"); g = g[g.protocol.str.startswith("ours") & g.model.str.contains("their design")].iloc[0]
    rows.append({"features": "Gaussian process (Sayyed et al. 2026, reimplemented)", "no delay: RMSE site": g.rmse_site, "no delay: RMSE mean": g.rmse_mean,
                 "no delay: coverage sites": g.cover90_site})
    return pd.DataFrame(rows)


def table2(runs: list, lots=(8, 9, 10)) -> pd.DataFrame:
    """Per policy, over the labelled wafers of the testing lots and the seeds: fraction measured, per-site RMSE, escape rate, coverage
    of the learned 90% intervals (mean depth under q, sites under q^s), and the realised cost per wafer at each setting,
    cost_n = error_n^2 / r_0^2 + price * measured_n + penalty * escape_n (units of r_0^2 = 0.04 um^2)."""
    rows_all = pd.concat([pd.read_csv(R / f / "decision_rows.csv") for f in runs], ignore_index=True)
    rows_all = rows_all[rows_all.lot.isin(lots) & rows_all.labelled]
    out = []
    for pol, label in POLICY_ROWS.items():
        lab = rows_all[rows_all.policy == pol]
        r = {"policy": label, "measured": lab.measured.mean(), "per-site RMSE (um)": np.sqrt(np.mean(lab.rmse_site ** 2)), "escapes": lab.escape.mean(),
             "coverage mean": 1 - lab.miss_mean.mean(), "coverage sites": lab.site_cov_qs.mean()}
        for name, price, pen in SETTINGS:
            r[f"cost {name}"] = np.mean(lab.mean_err ** 2 / R0SQ + price * lab.measured.astype(float) + pen * lab.escape.astype(float))
        out.append(r)
    return pd.DataFrame(out)


def fig_stream(run: str, policy: str, out: Path, name: str, seed: int = 0):
    """Figure 2: the belief along the ten-lot stream under one policy and seed: the predicted mean depth with its learned interval;
    measured wafers as black dots, skipped ones as white dots (their true mean depth, never seen by the belief)."""
    rows = pd.read_csv(R / run / "decision_rows.csv"); r = rows[(rows.policy == policy) & (rows.seed == seed)].sort_values("t")
    starts = [int(t) for t, l, lp in zip(r.t, r.lot, r.lot.shift(1)) if lp != l]
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    half = r.q * Z90 * r.pred_sd
    ax.fill_between(r.t, r.pred_mean - half, r.pred_mean + half, color=BLUE, alpha=0.18, linewidth=0, label="learned interval")
    ax.plot(r.t, r.pred_mean, color=BLUE, lw=1.5, label="predicted mean depth")
    lab = r[r.labelled & r.measured]; skip = r[r.labelled & ~r.measured]
    ax.plot(lab.t, lab.meas_mean, "o", color="black", ms=3.5, label="measured wafer")
    ax.plot(skip.t, skip.meas_mean, "o", mfc="white", mec="black", mew=0.8, ms=3.5, label="not measured")
    lo, hi = r.pred_mean.min() - 0.9, r.pred_mean.max() + 1.1
    ax.set_ylabel("mean depth (µm)"); ax.set_ylim(lo, hi); ax.set_xlim(r.t.min() - 1, r.t.max() + 1)
    for s in starts:
        ax.axvline(s - 0.5, color=GREY, lw=0.6, ls=":")
    ax.grid(alpha=0.25, linewidth=0.6); ax.spines[["top", "right"]].set_visible(False)
    t8 = int(r[r.lot >= 8].t.min()); ax.axvspan(t8 - 0.5, r.t.max() + 1, color=GREY, alpha=0.10, linewidth=0)
    ax.text((t8 + r.t.max()) / 2, lo + 0.15, "testing lots", fontsize=9, color="#52514e", ha="center")
    for s, L in zip(starts, sorted(set(r.lot))):
        ax.text(s + 0.3, hi - 0.25, f"lot {L}", fontsize=8, color="#52514e")
    ax.set_xlabel("wafer index in processing order")
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    h, labels = ax.get_legend_handles_labels()
    labels = [{"predicted mean depth": "predicted\nmean depth", "learned interval": "learned\ninterval"}.get(t, t) for t in labels]
    fig.legend(h, labels, loc="center left", bbox_to_anchor=(0.8, 0.55), frameon=False, fontsize=9, handlelength=1.6, labelspacing=0.9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper"); ap.add_argument("--prediction", default="final_2026-11-04_prediction_5seeds_aci"); ap.add_argument("--gpr", default="gpr_2026-10-30")
    ap.add_argument("--policies", default="final_2026-10-30_tol0.15,final_2026-10-30_tol0.15_rl,final_2026-10-30_tol0.15_dp", help="the decision runs at tolerance 0.15 um")
    a = ap.parse_args(argv)
    out = ROOT / "results" / a.out; out.mkdir(parents=True, exist_ok=True)
    t1 = table1(a.prediction, a.gpr); t1.to_csv(out / "table1_prediction.csv", index=False)
    t2 = table2(a.policies.split(",")); t2.to_csv(out / "table2_policies.csv", index=False)
    fig_stream(a.policies.split(",")[1], "rl (tol0.15_p2_fn4)", out, "fig2_ppo_stream")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print("Table 1\n", t1, "\n\nTable 2\n", t2)
    print("written to", out)


if __name__ == "__main__":
    main()
