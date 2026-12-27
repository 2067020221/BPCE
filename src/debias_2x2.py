# -*- coding: utf-8 -*-
"""M2: 2x2 zero-coupling debiasing attribution (in-sample/OOF x OLS/ridge).

Identical zero-coupling generator, D grid and seeds as the published P2
simulation (_bpce_esc_strong_baselines.py, seeds 0..19) so that any reduction
in spurious correlation can be attributed to out-of-fold fitting, ridge
penalization, or their combination rather than confounded with both.
"""
import os as _os, sys, json, time
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, _CFG["outputs"]["results_dir"])
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import bpce_toolbox as tb

t0 = time.time()
_W = _CFG["windows"]
ALPHA = float(_W["ridge_alpha"])
K, SEED = _W["folds"], _W["fold_seed"]
METHODS = ["insample_ols0", "oof_ols0", "insample_ridge100", "oof_ridge100"]


def corr(a, b):
    return float(pearsonr(a, b)[0])


def insample(X, e, alpha):
    Xc = X - X.mean(0)
    ec = e - e.mean()
    if alpha == 0.0:
        beta = np.linalg.lstsq(Xc, ec, rcond=None)[0]
    else:
        beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ ec)
    return corr(Xc @ beta, e)


def oof(X, e, alpha):
    pred = np.zeros(len(e))
    for tr, te in KFold(K, shuffle=True, random_state=SEED).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        if alpha == 0.0:
            beta = np.linalg.lstsq(Xtr, e[tr] - e[tr].mean(), rcond=None)[0]
        else:
            beta = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(X.shape[1]),
                                   Xtr.T @ (e[tr] - e[tr].mean()))
        pred[te] = Xte @ beta
    return corr(pred, e)


rows = []
for D in [20, 60, 120, 200, 400]:
    acc = {m: [] for m in METHODS}
    for seed in range(20):
        X, e, _ = tb.simulate_pair(T=200, D=D, coupling=0.0, seed=seed)
        acc["insample_ols0"].append(insample(X, e, 0.0))
        acc["oof_ols0"].append(oof(X, e, 0.0))
        acc["insample_ridge100"].append(insample(X, e, ALPHA))
        acc["oof_ridge100"].append(oof(X, e, ALPHA))
    row = {"D": D, "T": 200, "n_rep": 20}
    for m in METHODS:
        a = np.array(acc[m])
        row[m] = float(a.mean())
        row[m + "_sd"] = float(a.std(ddof=1))
        row[m + "_mean_abs"] = float(np.abs(a).mean())
        row[m + "_fp03"] = float((np.abs(a) > 0.3).mean())
    row["penalty_effect_insample"] = row["insample_ols0"] - row["insample_ridge100"]
    row["oof_effect_at_lambda0"] = row["insample_ols0"] - row["oof_ols0"]
    row["oof_effect_at_lambda100"] = row["insample_ridge100"] - row["oof_ridge100"]
    rows.append(row)
    print("D=%3d | " % D + " ".join("%s=%+.3f" % (m, row[m]) for m in METHODS), flush=True)

Ds = [r["D"] for r in rows]
out = {
    "meta": dict(generator="tb.simulate_pair(T=200, coupling=0, seed=0..19)",
                 D=Ds, T=200, n_rep=20, alpha=ALPHA, k=K, seed=SEED,
                 note="2x2 attribution: out-of-fold vs in-sample crossed with lambda=0 OLS vs lambda=100 ridge"),
    "rows": rows,
    "slope_vs_D": {m: float(np.polyfit(Ds, [r[m] for r in rows], 1)[0]) for m in METHODS},
    "slope_abs_vs_D": {m: float(np.polyfit(Ds, [r[m + "_mean_abs"] for r in rows], 1)[0]) for m in METHODS},
    "runtime_s": round(time.time() - t0, 1),
}
json.dump(out, open(_os.path.join(_RES, "_bpce_debias_2x2.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("SLOPES", out["slope_vs_D"], "RUNTIME", out["runtime_s"], flush=True)
