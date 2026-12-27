# -*- coding: utf-8 -*-
"""Primary-window (task2+3) fold-protocol audit for BPCE.

Runs the same four fold protocols as _bpce_cv_leakage.py on the exact primary
analysis window set (task2+3 pooled windows, n=20 ROR-labeled subjects), so
that absolute coupling and the ROR association are evaluated under one
protocol family.
"""
import os, os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_D = _CFG["data"]

BASE = _os.path.join(_ROOT, _D["discovery_time_series"].split("/")[0], "data_anes")
ESC = BASE + "/esc"
TS = os.path.join(BASE, "ts", _D["discovery_parcellations"]["primary_156"])
WIN = _W["length_TR"]
STEP = _W["step_TR"]
GAP = _W["gap_windows"]
NPC = _W["pca_components"]
ALPHA = _W["ridge_alpha"]
K = _W["folds"]
SEED = _W["fold_seed"]

t0 = time.time()
lor = {}
for r in csv.DictReader(open(BASE + "/LOR_ROR_Timing.csv")):
    ro = r["ROR time (TR in task3)"].strip()
    lor[r["Subject"].strip()] = int(ro) if ro.lstrip("-").isdigit() else None
SUBS = sorted([s for s in lor if lor[s] is not None and
               all(_os.path.exists(f"{TS}/{s}_task-imagery_run-{k}.tsv") and
                   _os.path.exists(f"{ESC}/{s}_task{k}_ESC.1D") for k in (2, 3))])
y = np.array([lor[s] for s in SUBS], float)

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
fcw, ew = {}, {}
for s in SUBS:
    fw, yy = [], []
    for run in (2, 3):
        d = raw[(s, run)][:, idx]
        e = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
        L = min(len(d), len(e))
        d, e = d[:L], e[:L]
        Xw = []
        for a in range(0, L - WIN + 1, STEP):
            w = d[a:a + WIN]
            z = (w - w.mean(0)) / (w.std(0) + 1e-8)
            Xw.append(np.corrcoef(z, rowvar=False)[iu])
        fw.append(np.array(Xw))
        yy.append(np.array([np.mean(e[a:a + WIN]) for a in range(0, L - WIN + 1, STEP)]))
    fcw[s] = np.vstack(fw)
    ew[s] = np.concatenate(yy)
pool = np.vstack([fcw[s] for s in SUBS])
pca = PCA(n_components=NPC, random_state=SEED).fit(pool)
Z = {s: pca.transform(fcw[s]) for s in SUBS}
print("n=", len(SUBS), "windows/subject:", {s: len(ew[s]) for s in SUBS}, flush=True)


def oof_custom(X, e, folds):
    pred = np.zeros(len(e))
    for tr, te in folds:
        tr = np.asarray(tr, int); te = np.asarray(te, int)
        sc = StandardScaler().fit(X[tr])
        pred[te] = Ridge(alpha=ALPHA).fit(sc.transform(X[tr]), e[tr]).predict(sc.transform(X[te]))
    return float(pearsonr(pred, e)[0])


def folds_random(n, seed=SEED):
    return list(KFold(K, shuffle=True, random_state=seed).split(np.arange(n)))


def folds_purged(n, seed=SEED):
    out = []
    for tr, te in KFold(K, shuffle=True, random_state=seed).split(np.arange(n)):
        tr2 = np.array([a for a in tr if np.all(np.abs(te - a) >= GAP)], int)
        out.append((tr2, te))
    return out


def folds_blocked_gap(n, k=K):
    bounds = np.linspace(0, n, k + 1).astype(int)
    out = []
    for f in range(k):
        te = np.arange(bounds[f], bounds[f + 1])
        tr = np.array([a for a in range(n) if a not in set(te) and
                       np.min(np.abs(te - a)) >= GAP], int)
        out.append((tr, te))
    return out


def folds_contiguous(n, k=K):
    return list(KFold(k, shuffle=False).split(np.arange(n)))


SCHEMES = {
    "random_kfold_main": folds_random,
    "purged_no_overlap": folds_purged,
    "contiguous_no_gap": folds_contiguous,
    "blocked_with_gap": folds_blocked_gap,
}
out = dict(meta=dict(window_set="task2+3", n=len(SUBS), win=WIN, step=STEP,
                     gap_windows=GAP, gap_TR=GAP * STEP, npc=NPC, alpha=ALPHA,
                     k=K, seed=SEED, windows_per_subject={s: len(ew[s]) for s in SUBS}))
for nm, fn in SCHEMES.items():
    est = {}
    for s in SUBS:
        est[s] = oof_custom(Z[s], ew[s], fn(len(ew[s])))
    v = np.array([est[s] for s in SUBS])
    r, p = pearsonr(v, y)
    sp, spp = spearmanr(v, y)
    rng = np.random.RandomState(SEED)
    perm = np.array([pearsonr(rng.permutation(v), y)[0] for _ in range(_S["permutation_draws_leakage"])])
    loo = np.array([pearsonr(np.delete(v, i), np.delete(y, i))[0] for i in range(len(v))])
    out[nm] = dict(est=est, r=float(r), p=float(p), spearman=float(sp), spearman_p=float(spp),
                   perm_p=float((np.abs(perm) >= abs(r)).mean()),
                   mean_bpce=float(v.mean()), sd_bpce=float(v.std(ddof=1)),
                   loo_all_same_sign=bool(np.all(np.sign(loo) == np.sign(r))))
    print(f"{nm:20s} BPCE={v.mean():+.3f}±{v.std(ddof=1):.3f}  ROR r={r:+.3f} "
          f"p={p:.4f} perm={out[nm]['perm_p']:.4f} LOO={out[nm]['loo_all_same_sign']}", flush=True)

# circular-shift null on the primary window set (random 5-fold)
shifts = [0, 20, 40, 60, 120]
shift_curve = {}
for sh in shifts:
    vals = [oof_custom(Z[s], np.roll(ew[s], sh), folds_random(len(ew[s])))
            for s in SUBS]
    shift_curve[str(sh)] = float(np.mean(vals))
out["shift_curve"] = shift_curve
out["shift_drop"] = float(shift_curve["0"] - np.mean([shift_curve[str(s)] for s in shifts[1:]]))
print("shift curve:", {k: round(v, 3) for k, v in shift_curve.items()},
      "shift_drop=", round(out["shift_drop"], 4), flush=True)

out["runtime_s"] = float(time.time() - t0)
json.dump(out, open(os.path.join(_ROOT, _CFG["outputs"]["results_dir"], "_bpce_primary_window_audit.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("SAVED in", round(out["runtime_s"], 1), "s", flush=True)
