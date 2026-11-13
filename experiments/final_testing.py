"""The final run on the testing lots (8, 9, 10), once. """

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online import data as D  # noqa: E402
from online import features as F  # noqa: E402
from online import policy as PO  # noqa: E402
from online import replay as RP  # noqa: E402
from online.session import Session  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
PRED_SETS = ("maps_only", "schedule_only", "no_schedule", "physics", "all_features", "fpca")


def score(rows: pd.DataFrame, lots) -> dict:
    """Scores over the labelled wafers of `lots`; `measured_fraction` over the wafers of those lots that could be
    measured (those with a map), so that measure-all reads 1."""
    r = rows[rows.labelled & rows.lot.isin(list(lots))]
    return dict(n=len(r), rmse_site=float(np.sqrt(np.mean(r.rmse_site ** 2))), rmse_mean=float(np.sqrt(np.mean(r.mean_err ** 2))),
                cover90_site=float(r.site_cov.mean()), cover90_mean=float(1 - r.miss_mean.mean()), cover90_site_qs=float(r.site_cov_qs.mean()), q_site_mean=float(r.q_site.mean()), out_rate=float(r.out.mean()), escape_rate=float(r.escape.mean()),
                measured_fraction=float(r.measured.mean()), q_mean=float(r.q.mean()))


def decision_task(spec, seed, s, O, groups, tol, test, train):
    """One policy (a Policy, or ("rl", run, checkpoint) loaded here) and coin seed: the per-wafer rows and the scores."""
    cfg = RP.ReplayConfig(delay="random", pi_min=0.1, calibration="aci", seed=seed, tol=tol)
    if isinstance(spec, tuple):
        sys.path.insert(0, str(ROOT / "experiments"))
        from stable_baselines3 import PPO
        from train_rl import RLPolicy
        run, ck = spec[1], spec[2]; pol = RLPolicy(PPO.load(ROOT / "results" / "runs" / run / ck, device="cpu"), None); pol.name = f"rl ({run.split('_', 2)[-1]})"
        holder = {}; pol.get = lambda holder=holder: holder["s"]
        sess = Session(s, O, groups, cfg); holder["s"] = sess; rows = []
        while True:
            sess.issue(); sess.decide(pol.probability(sess.info())); rows.append(sess.row())
            if not sess.next():
                break
        rows = pd.DataFrame(rows)
    else:
        pol = spec; rows = RP.replay(s, O, groups, pol, cfg)
    rows["policy"] = pol.name; rows["seed"] = seed
    return pol.name, rows, dict(**{f"test_{k}": v for k, v in score(rows, test).items()}, **{f"train_{k}": v for k, v in score(rows, train).items()})


def run_session(stream, O, groups, policy, cfg):
    sess = Session(stream, O, groups, cfg); rows = []
    while True:
        sess.issue(); sess.decide(policy.probability(sess.info())); rows.append(sess.row())
        if not sess.next():
            break
    return pd.DataFrame(rows), sess


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--cache", default=str(D.CACHE)); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rl", nargs="*", default=[], help="run:checkpoint pairs of chosen RL policies to evaluate")
    ap.add_argument("--dry-run", action="store_true", help="rehearse on the training lots only: lots 6-7 stand in for the testing lots (no unlock needed)")
    ap.add_argument("--sets", default=",".join(PRED_SETS), help="input sets for the prediction part"); ap.add_argument("--no-decision", action="store_true", help="prediction part only")
    ap.add_argument("--no-prediction", action="store_true", help="decision part only"); ap.add_argument("--planners", default="", help="run only these planners, as price:penalty pairs in um^2, e.g. 0.08:0,0.08:0.16,0.02:0.16")
    ap.add_argument("--tol", type=float, default=0.3, help="tolerance on the mean depth (um): a wafer off by more than this is out; out and unmeasured = an escape")
    ap.add_argument("--only-rl", action="store_true", help="run only the RL policies given with --rl")
    ap.add_argument("--pred-calibration", default="none", choices=("none", "aci"), help="coverage layer in the prediction part: none (the belief's own intervals, q = 1) or aci (the aggregated multipliers)")
    ap.add_argument("--dps", default="", help="run only these dynamic-programming planners, as price:penalty pairs in um^2")
    ap.add_argument("--jobs", type=int, default=1, help="parallel (policy, seed) tasks in the decision part")
    a = ap.parse_args(argv)
    out = ROOT / "results" / "runs" / a.tag
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten, choose a new --tag")
    out.mkdir(parents=True)
    if a.dry_run:
        s = D.load_stream(Path(a.cache), "training"); test, train = (6, 7), (2, 3, 4, 5)
    else:
        s = D.load_stream(Path(a.cache), "all"); test, train = D.TESTING_LOTS, tuple(L for L in D.TRAINING_LOTS if L >= 2)
    bs = F.blind_preprocess(D.load_stream(Path(a.cache), "training"))   # the outcome-blind preprocessing is decided on the training lots only
    print("stream:", s.n, "wafers; labelled per lot:", {int(L): int(s.labelled[s.lot == L].sum()) for L in sorted(set(s.lot.tolist()))})
    # prediction
    # every input set x delay x seed of the delay draw (with every wafer measured the seed only moves the delays, so
    # the no-delay runs are identical across seeds); prediction.csv holds the mean over seeds and the sd across them
    pred_rows, seed_rows, sizes = [], [], {}
    from joblib import Parallel, delayed

    def pred_task(which, delay, seed):
        O, names, groups = F.input_set(s, bs, which)
        rows, sess = run_session(s, O, groups, PO.MeasureAll(), RP.ReplayConfig(delay=delay, calibration=a.pred_calibration, seed=seed))
        return dict(input_set=which, delay=str(delay), seed=seed, n_inputs=O.shape[1], **{f"test_{k}": v for k, v in score(rows, test).items()}, **{f"train_{k}": v for k, v in score(rows, train).items()}), \
            {k: float(v) for k, v in sess.stds.items() if np.isscalar(v)}
    tasks = [(w, d, sd) for w in ([] if a.no_prediction else a.sets.split(",")) for d in (0, "random") for sd in range(a.seeds)]
    for (w, d, sd), (r, st) in zip(tasks, Parallel(n_jobs=a.jobs, verbose=5)(delayed(pred_task)(*t) for t in tasks)):
        seed_rows.append(r)
        if sd == 0:
            sizes[f"{w}, delay {d}"] = st
    if seed_rows:
        per_seed = pd.DataFrame(seed_rows); num = [c for c in per_seed.columns if c not in ("input_set", "delay", "seed", "n_inputs")]
        for (w, d), g in per_seed.groupby(["input_set", "delay"], sort=False):
            pred_rows.append(dict(input_set=w, delay=d, n_inputs=int(g.n_inputs.iloc[0]), seeds=len(g), calibration=a.pred_calibration, **g[num].mean().to_dict(), **{f"{c}_sd": float(g[c].std(ddof=0)) for c in ("test_rmse_site", "test_rmse_mean", "test_cover90_site", "test_cover90_mean", "test_cover90_site_qs")}))
            print(f"prediction {w:14s} delay {d:6s}: testing lots {pred_rows[-1]['test_rmse_site']:.3f}/{pred_rows[-1]['test_rmse_mean']:.3f} (sd over seeds {pred_rows[-1]['test_rmse_site_sd']:.3f})  training lots 2-7 {pred_rows[-1]['train_rmse_site']:.3f}/{pred_rows[-1]['train_rmse_mean']:.3f}")
    pred = pd.DataFrame(pred_rows)
    if not a.no_prediction:
        pred.to_csv(out / "prediction.csv", index=False); pd.DataFrame(seed_rows).to_csv(out / "prediction_seeds.csv", index=False); json.dump(sizes, open(out / "stds.json", "w"), indent=1)
    if a.no_decision:
        (out / "README.md").write_text(f"# Final run, prediction part only, input sets {a.sets} ({date.today().isoformat()})\n\nThe ten-lot stream in time order, the belief learning online from lot 1; scores on the testing lots 8-10. "
                                       f"Every wafer measured, coverage layer {a.pred_calibration}; {a.seeds} seeds of the delay draw: prediction.csv the mean over seeds (and the sd across them), prediction_seeds.csv each seed.\n")
        print("written to", out); return
    # decision
    O, names, groups = F.input_set(s, bs, "physics")
    if a.dps:
        policies = [PO.DPPlanner(float(p.split(":")[0]), float(p.split(":")[1])) for p in a.dps.split(",")]
    elif a.planners:
        policies = [PO.VoIPlanner(float(p.split(":")[0]), float(p.split(":")[1])) for p in a.planners.split(",")]
    elif a.only_rl:
        policies = []
    else:
        policies = (PO.standard_set() + [PO.VoIPlanner(0.08, 0.0), PO.VoIPlanner(0.08, 0.16), PO.VoIPlanner(0.02, 0.16)] + PO.planner_set(fn_penalty=0.5)
                    + [PO.EscapeRisk(th) for th in (0.05, 0.1, 0.2, 0.4)])
    specs = list(policies) + [("rl",) + tuple(spec.split(":")) for spec in a.rl]
    from joblib import Parallel, delayed
    out_tasks = Parallel(n_jobs=a.jobs, verbose=5)(delayed(decision_task)(spec, seed, s, O, groups, a.tol, test, train) for spec in specs for seed in range(a.seeds))
    dec_rows, per_wafer = [], []
    for i in range(len(specs)):
        chunk = out_tasks[i * a.seeds:(i + 1) * a.seeds]; name = chunk[0][0]
        per_wafer += [c[1] for c in chunk]; sm = pd.DataFrame([c[2] for c in chunk])
        dec_rows.append(dict(policy=name, seeds=a.seeds, **sm.mean().to_dict(), test_escape_rate_sd=float(sm.test_escape_rate.std(ddof=0)), test_measured_sd=float(sm.test_measured_fraction.std(ddof=0))))
        print(f"decision {name:50s}: testing lots measured {dec_rows[-1]['test_measured_fraction']:.2f} per site {dec_rows[-1]['test_rmse_site']:.3f} escapes {dec_rows[-1]['test_escape_rate']:.3f} coverage {dec_rows[-1]['test_cover90_mean']:.2f}")
    dec = pd.DataFrame(dec_rows).sort_values("test_measured_fraction"); dec.to_csv(out / "decision.csv", index=False)
    pd.concat(per_wafer, ignore_index=True).to_csv(out / "decision_rows.csv", index=False)
    (out / "README.md").write_text(f"# {'Rehearsal on the training lots (lots 6-7 standing in for the testing lots)' if a.dry_run else 'Final run on the testing lots 8-10'} ({date.today().isoformat()}), tolerance {a.tol} um\n\n"
                                   f"The stream in time order, the belief learning online from lot 1; scores on lots {list(test)} (train_* columns: lots {list(train)} of the same run, for reference). "
                                   f"prediction.csv, decision.csv ({a.seeds} coin seeds), decision_rows.csv, stds.json.\n")
    print("written to", out)


if __name__ == "__main__":
    main()
