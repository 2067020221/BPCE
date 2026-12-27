# -*- coding: utf-8 -*-
"""OOF prediction-error audit for incremental-information comparisons.

Signed Pearson correlation difference is not a predictive-performance metric:
when a baseline correlation is negative, adding features can move r toward zero
without improving squared prediction error. This script recomputes out-of-fold
MSE, RMSE and R^2 for every comparator under the identical primary blocked-plus-gap
protocol and reports paired prediction-error differences.
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_W = _CFG["windows"]
_D = _CFG["data"]
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, _CFG["outputs"]["results_dir"])
import numpy as np, pandas as pd
from scipy.stats import pearsonr, t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

t0 = time.time()
BASE = _os.path.join(_ROOT, _D["discovery_esc"], "..")
ESC = _os.path.join(_ROOT, _D["discovery_esc"])
TS = _os.path.join(_ROOT, _D["discovery_time_series"], _D["discovery_parcellations"]["primary_156"])
WIN, STEP, GAP, NPC, ALPHA, K, SEED = (
    _W["length_TR"], _W["step_TR"], _W["gap_windows"], _W["pca_components"],
    _W["ridge_alpha"], _W["folds"], _W["fold_seed"])

lor = {}
for r in csv.DictReader(open(_os.path.join(_ROOT, _D["discovery_timing_csv"]), encoding="utf-8-sig")):
    ro = r["ROR time (TR in task3)"].strip()
    lor[r["Subject"].strip()] = int(ro) if ro.lstrip("-").isdigit() else None
SUBS = sorted([s for s in lor if lor[s] is not None and
               all(_os.path.exists(f"{TS}/{s}_task-imagery_run-{k}.tsv") and
                   _os.path.exists(f"{ESC}/{s}_task{k}_ESC.1D") for k in (2, 3))])

raw, good = {}, None
for s in SUBS:
    for run in (2, 3):
        d = pd.read_csv(f"{TS}/{s}_task-imagery_run-{run}.tsv", sep="\t",
                        skiprows=1, header=None).values.astype(float)
        raw[(s, run)] = d
        g = np.isfinite(d).all(0)
        good = g if good is None else (good & g)
idx = np.where(good)[0]
iu = np.triu_indices(len(idx), 1)
fcw, ew, run_id, win_pos = {}, {}, {}, {}
for s in SUBS:
    fw, yy, rr, pp = [], [], [], []
    for run in (2, 3):
        d = raw[(s, run)][:, idx]
        e = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
        L = min(len(d), len(e))
        d, e = d[:L], e[:L]
        starts = list(range(0, L - WIN + 1, STEP))
        Xw = []
        for a in starts:
            w = d[a:a + WIN]
            z = (w - w.mean(0)) / (w.std(0) + 1e-8)
            Xw.append(np.corrcoef(z, rowvar=False)[iu])
        fw.append(np.array(Xw))
        yy.append(np.array([np.mean(e[a:a + WIN]) for a in starts]))
        rr.append(np.full(len(starts), run))
        pp.append(np.arange(len(starts), dtype=float))
    fcw[s] = np.vstack(fw)
    ew[s] = np.concatenate(yy)
    run_id[s] = np.concatenate(rr)
    win_pos[s] = np.concatenate(pp)

N = len(ew[SUBS[0]])
pool = np.vstack([fcw[s] for s in SUBS])
pca = PCA(n_components=NPC, random_state=SEED).fit(pool)
Z = {s: pca.transform(fcw[s]) for s in SUBS}

def time_features(s, kind):
    u = win_pos[s] / max(N - 1, 1)
    if kind == "linear":
        return np.column_stack([u])
    knots = np.linspace(0.0, 1.0, 8)
    B = np.zeros((N, len(knots) + 2))
    B[:, 0] = 1.0
    B[:, 1] = u
    for j in range(2, len(knots) + 2):
        B[:, j] = np.maximum(0.0, u - knots[j - 2]) ** 3
    return np.column_stack([B, (run_id[s] == 3).astype(float)])

def esc_block_mean(e, a, length):
    lo = max(0, a)
    hi = max(lo + 1, min(len(e), a + length))
    return float(e[lo:hi].mean())

def pk_features(s, block=WIN, nlags=4):
    out = np.zeros((N, nlags), float)
    for run in (2, 3):
        m = np.where(run_id[s] == run)[0]
        er = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
        for j, gidx in enumerate(m):
            a = j * STEP
            for L in range(1, nlags + 1):
                out[gidx, L - 1] = esc_block_mean(er, a - L * block, block)
    return out

FEATS = {}
for s in SUBS:
    tl = time_features(s, "linear")
    ts_ = time_features(s, "spline")
    pk = pk_features(s)
    FEATS[s] = {
        "FC_only": Z[s],
        "time_linear": tl,
        "time_spline": ts_,
        "pk_history": pk,
        "time_spline+pk_history": np.column_stack([ts_, pk]),
        "FC+time_linear": np.column_stack([Z[s], tl]),
        "FC+time_spline": np.column_stack([Z[s], ts_]),
        "FC+pk_history": np.column_stack([Z[s], pk]),
        "FC+time_spline+pk_history": np.column_stack([Z[s], ts_, pk]),
    }
MODELS = list(FEATS[SUBS[0]].keys())

bounds = np.linspace(0, N, K + 1).astype(int)
FOLDS = []
for f in range(K):
    te = np.arange(bounds[f], bounds[f + 1])
    tr = np.array([a for a in range(N) if a not in set(te) and
                   np.min(np.abs(te - a)) >= GAP], int)
    FOLDS.append((tr, te))

def oof_pred(X, e):
    pred = np.zeros(len(e))
    for tr, te in FOLDS:
        sc = StandardScaler().fit(X[tr])
        pred[te] = Ridge(alpha=ALPHA).fit(sc.transform(X[tr]), e[tr]).predict(sc.transform(X[te]))
    return pred

def err_metrics(pred, e):
    mse = float(np.mean((pred - e) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(1 - np.sum((pred - e) ** 2) / np.sum((e - e.mean()) ** 2))
    r = float(pearsonr(pred, e)[0])
    return dict(mse=mse, rmse=rmse, r2=r2, r=r, abs_r=abs(r))

PRED = {m: {s: oof_pred(FEATS[s][m], ew[s]) for s in SUBS} for m in MODELS}
per_subject = {m: {s: err_metrics(PRED[m][s], ew[s]) for s in SUBS} for m in MODELS}
out = dict(meta=dict(protocol="blocked_zero_overlap_60TR_gap", n=len(SUBS),
                     windows=N, win=WIN, step=STEP, gap_TR=GAP * STEP,
                     npc=NPC, alpha=ALPHA, k=K, seed=SEED,
                     note="Signed r differences are not performance gains; use paired MSE/RMSE/R2."))

def summarize(m):
    arr = {k: np.array([per_subject[m][s][k] for s in SUBS]) for k in ("mse", "rmse", "r2", "r", "abs_r")}
    return {k: dict(mean=float(v.mean()), sd=float(v.std(ddof=1))) for k, v in arr.items()}

out["models"] = {m: summarize(m) for m in MODELS}
out["per_subject"] = per_subject

def paired(first, second, key):
    """first - second; negative MSE/RMSE or positive R2 means first is better."""
    d = np.array([per_subject[first][s][key] - per_subject[second][s][key] for s in SUBS])
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else 0.0
    rng = np.random.RandomState(SEED)
    boot = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(3000)])
    return dict(mean=float(d.mean()), p=float(2 * tdist.sf(abs(t), len(d) - 1)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                n_better=int(np.sum(d < 0)) if key in ("mse", "rmse") else int(np.sum(d > 0)))

PAIRS = [
    ("FC+time_linear", "time_linear"),
    ("FC+time_spline", "time_spline"),
    ("FC+pk_history", "pk_history"),
    ("FC+time_spline+pk_history", "time_spline+pk_history"),
    ("FC_only", "time_linear"),
    ("FC_only", "time_spline"),
    ("FC_only", "pk_history"),
]
out["paired_error"] = {f"{a} - {b}": {k: paired(a, b, k) for k in ("mse", "rmse", "r2", "r")}
                       for a, b in PAIRS}
p_out = _os.path.join(_RES, "_bpce_oof_error_metrics.json")
json.dump(out, open(p_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("WROTE", p_out, "in", round(time.time() - t0, 1), "s")
for nm, v in out["paired_error"].items():
    print(f"{nm:46s} dMSE={v['mse']['mean']:+.4f} p={v['mse']['p']:.4g} "
          f"n_better={v['mse']['n_better']}/20 | dR2={v['r2']['mean']:+.4f} p={v['r2']['p']:.4g} "
          f"| dr={v['r']['mean']:+.4f}")
