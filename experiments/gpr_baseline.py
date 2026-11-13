"""Reimplementation of Sayyed, Mehraban, Zieger, Seifert, Haase, Langer & Kuhn, "Knowledge-Enhanced Embedding for
Virtual Metrology with Uncertainty Quantification in the Bosch Etching Process", Proc. SPIE 13984, 139840C (2026).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online import data as D  # noqa: E402
from online import functional as FN  # noqa: E402
from online.model import Z90  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOCS = ["F2", "D4", "H4", "B6", "F6", "J6", "D8", "H8", "F10"]
MAX_FEATURES, THRESHOLDS = 45, np.round(np.arange(0.3, 0.71, 0.05), 2)
NUS, LENGTH_SCALES = (0.5, 1.5, 2.5), (1.0, 3.0, 10.0, 30.0)


def embedding(X: np.ndarray, train: np.ndarray, channels) -> tuple[np.ndarray, list, FN.FunctionalBasis]:
    """Stage 1 with the basis fitted on the training wafers `train` (online/functional.py)."""
    fb = FN.fit(X[train], channels); E, names = FN.descriptors(X, fb)
    return E, names, fb


def select(Z: np.ndarray, y: np.ndarray, train: np.ndarray, rng) -> np.ndarray:
    """Their correlation filter: threshold chosen by 5-fold CV RMSE on the training wafers (one GPR, default kernel), capped at MAX_FEATURES."""
    Zt, yt = Z[train], y[train]; corr = np.array([abs(np.corrcoef(Zt[:, j], yt)[0, 1]) if Zt[:, j].std() > 0 else 0.0 for j in range(Z.shape[1])]); corr = np.nan_to_num(corr)
    best, best_rmse = None, np.inf
    for th in THRESHOLDS:
        cols = np.flatnonzero(corr >= th)
        if len(cols) == 0:
            continue
        cols = cols[np.argsort(-corr[cols])][:MAX_FEATURES]; errs = []
        for tr_i, te_i in KFold(5).split(Zt):
            m = fit_gpr(Zt[tr_i][:, cols], yt[tr_i], grid=False); errs.append(np.mean((m.predict(standardise(Zt[te_i][:, cols], Zt[tr_i][:, cols])) - yt[te_i]) ** 2))
        rmse = float(np.sqrt(np.mean(errs)))
        if rmse < best_rmse:
            best, best_rmse = cols, rmse
    return best


def standardise(Z, ref):
    mu, sd = ref.mean(0), ref.std(0); sd = np.where(sd > 1e-9, sd, 1.0); return (Z - mu) / sd


def fit_gpr(Z, y, grid=True):
    """A scaled Matern plus white noise; with grid=True the length scale and nu by 5-fold CV error (their GridSearchCV), then refit."""
    Zs = standardise(Z, Z); ym = y.mean()
    def make(ls, nu):
        k = ConstantKernel(1.0) * Matern(length_scale=ls, nu=nu) + WhiteKernel(noise_level=0.1)
        return GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not grid:
            return _Wrap(make(3.0, 1.5).fit(Zs, y - ym), ym)
        best, best_err = None, np.inf
        for nu in NUS:
            for ls in LENGTH_SCALES:
                errs = []
                for tr_i, te_i in KFold(5).split(Zs):
                    m = make(ls, nu).fit(Zs[tr_i], y[tr_i] - y[tr_i].mean()); errs.append(np.mean((m.predict(Zs[te_i]) + y[tr_i].mean() - y[te_i]) ** 2))
                err = float(np.mean(errs))
                if err < best_err:
                    best, best_err = (ls, nu), err
        return _Wrap(make(*best).fit(Zs, y - ym), ym)


class _Wrap:
    def __init__(self, model, ym):
        self.model, self.ym = model, ym

    def predict(self, Zs, return_std=False):
        if return_std:
            mu, sd = self.model.predict(Zs, return_std=True); return mu + self.ym, sd
        return self.model.predict(Zs) + self.ym


def run_split(Z: np.ndarray, names, Y: np.ndarray, train: np.ndarray, test: np.ndarray, extra=None, label=""):
    """One GPR per column of Y (a site); returns predictions and predictive std (white noise included) on the test wafers
    and the number of selected features."""
    P = np.zeros((len(test), Y.shape[1])); S = np.zeros_like(P); n_sel = []
    for j in range(Y.shape[1]):
        y = Y[:, j]; cols = select(Z, y, train, None)
        Zj = Z[:, cols] if extra is None else np.c_[Z[:, cols], extra]
        m = fit_gpr(Zj[train], y[train]); P[:, j], S[:, j] = m.predict(standardise(Zj[test], Zj[train]), return_std=True); n_sel.append(len(cols))
    return P, S, float(np.mean(n_sel))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--cache", default=str(D.CACHE))
    a = ap.parse_args(argv)
    out = ROOT / "results" / "runs" / a.tag
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten, choose a new --tag")
    out.mkdir(parents=True)
    s = D.load_stream(Path(a.cache), "all"); X, channels = FN.load_signals(a.cache, s.keys); lab = s.labelled
    nine = pd.read_csv(Path(a.cache) / "nine_point.csv").dropna(subset=["si_etch"]); Y9 = nine.pivot(index="key", columns="loc_id", values="si_etch").reindex(columns=LOCS)
    y9 = np.full((s.n, 9), np.nan)
    for i, k in enumerate(s.keys):
        if k in Y9.index:
            y9[i] = Y9.loc[k].to_numpy(float)
    j9 = [s.sites.index(n) for n in LOCS]; pos = np.minimum(s.position, 10).astype(float)[:, None]; rows = []

    def record(protocol, model, Yt, P, S, nine_cols=None, n_sel=np.nan):
        e = P - Yt; m = P.mean(1) - Yt.mean(1)
        r = dict(protocol=protocol, model=model, n_test=len(Yt), n_features=n_sel, rmse_site=float(np.sqrt(np.mean(e ** 2))), rmse_mean=float(np.sqrt(np.mean(m ** 2))), mse_mean=float(np.mean(m ** 2)),
                 cover90_site=float(np.mean(np.abs(e) <= Z90 * S)))
        if nine_cols is not None:
            e9 = P[:, nine_cols] - Yt[:, nine_cols]; r["rmse_nine"] = float(np.sqrt(np.mean(e9 ** 2)))
        rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    # their split, their targets (9-point depths): the number to set against 116.1 nm
    have9 = ~np.isnan(y9).any(1); train = np.flatnonzero(have9 & (s.lot <= 5)); test = np.flatnonzero(have9 & np.isin(s.lot, [6, 7, 9]))
    Z, names, fb = embedding(X, train, channels); print("embedding:", Z.shape[1], "descriptors from", len(fb.signals), "signals:", fb.signals)
    fb.cleaning.round(3).to_csv(out / "signal_cleaning_sayyed_split.csv", index=False)
    P, S, n_sel = run_split(Z, names, y9, train, test); record("Sayyed split, 9-point targets", "GPR, sensors only (their design)", y9[test], P, S, list(range(9)), n_sel)
    P, S, n_sel = run_split(Z, names, y9, train, test, extra=pos); record("Sayyed split, 9-point targets", "GPR, sensors + position id", y9[test], P, S, list(range(9)), n_sel)
    # their split on the 89-point maps
    train = np.flatnonzero(lab & (s.lot <= 5)); test = np.flatnonzero(lab & np.isin(s.lot, [6, 7, 9]))
    P, S, n_sel = run_split(Z, names, s.maps, train, test); record("Sayyed split, 89-point maps", "GPR, sensors only (their design)", s.maps[test], P, S, j9, n_sel)
    P, S, n_sel = run_split(Z, names, s.maps, train, test, extra=pos); record("Sayyed split, 89-point maps", "GPR, sensors + position id", s.maps[test], P, S, j9, n_sel)
    # the paper's split
    train = np.flatnonzero(lab & (s.lot <= 7)); test = np.flatnonzero(lab & (s.lot >= 8))
    Z, names, fb = embedding(X, train, channels); fb.cleaning.round(3).to_csv(out / "signal_cleaning_our_split.csv", index=False)
    P, S, n_sel = run_split(Z, names, s.maps, train, test); record("ours: train lots 1-7, test lots 8-10, 89-point maps", "GPR, sensors only (their design)", s.maps[test], P, S, j9, n_sel)
    P, S, n_sel = run_split(Z, names, s.maps, train, test, extra=pos); record("ours: train lots 1-7, test lots 8-10, 89-point maps", "GPR, sensors + position id", s.maps[test], P, S, j9, n_sel)
    df = pd.DataFrame(rows); df.to_csv(out / "gpr.csv", index=False); pd.set_option("display.width", 220); print(df.round(3).to_string(index=False))
    (out / "README.md").write_text(f"# Sayyed et al. 2026 reimplemented ({date.today().isoformat()})\n\nSignal cleaning (constant or non-temporal signals and the SF6 phase reference dropped; signal_cleaning_*.csv), fPCA per signal and cycle (95% variance, at most 6 components), 7 descriptors per component over the cycles, "
                                   "correlation filter with the threshold by 5-fold CV (cap 45), one Matern+white GPR per site with the length scale and nu by 5-fold CV. cover90_site: fraction of test sites inside the GPR's 90% predictive interval (mean +- 1.645 sd, white noise included). Their reported numbers on their split and targets: RMSE 116.1 nm; baseline 194.6 nm.\n\n```\n" + df.round(3).to_string(index=False) + "\n```\n")
    print("written to", out)


if __name__ == "__main__":
    main()
