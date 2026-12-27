# -*- coding: utf-8 -*-
"""Overlapping-window / fold-leakage audit for BPCE (real data, task2_only).

Compares random KFold (main) against purged and blocked-gap CV that forbid any
training/test window overlap (gap = WIN/STEP = 3 windows = 60 TR).
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_SIM = _CFG["simulation"]
WIN, STEP, NPC, ALPHA, K, SEED = (_W["length_TR"], _W["step_TR"], _W["pca_components"],
                                  _W["ridge_alpha"], _W["folds"], _W["fold_seed"])


BASE = _os.path.join(_ROOT, "data", "data_anes")
ESC = BASE + "/esc"
TS = BASE + "/ts/GSR_bp"
GAP = _W["gap_windows"]
ror = {}
for r in csv.DictReader(open(BASE + "/LOR_ROR_Timing.csv")):
    b = r["ROR time (TR in task3)"].strip()
    ror[r["Subject"].strip()] = int(b) if b.lstrip("-").isdigit() else None
SUBS = sorted([s for s in ror if ror[s] is not None])
y = np.array([ror[s] for s in SUBS], float)

raw, esc = {}, {}
for s in SUBS:
    raw[s] = pd.read_csv(f"{TS}/{s}_task-imagery_run-2.tsv", sep="\t", skiprows=1, header=None).values.astype(float)
    esc[s] = np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")
good = None
for s in SUBS:
    g = np.isfinite(raw[s]).all(0)
    good = g if good is None else (good & g)
idx = np.where(good)[0]; iu = np.triu_indices(len(idx), 1)
fcw, ew = {}, {}
for s in SUBS:
    d = raw[s][:, idx]; e = esc[s]; L = min(len(d), len(e)); d, e = d[:L], e[:L]
    aa = list(range(0, L - WIN + 1, STEP))
    fcw[s] = np.array([np.corrcoef(((d[a:a+WIN]-d[a:a+WIN].mean(0))/(d[a:a+WIN].std(0)+1e-8)), rowvar=False)[iu] for a in aa])
    ew[s] = np.array([np.mean(e[a:a+WIN]) for a in aa])
pool = np.vstack([fcw[s] for s in SUBS])
pca = PCA(n_components=NPC, random_state=SEED).fit(pool)
Z = {s: pca.transform(fcw[s]) for s in SUBS}
print("task2 windows/subject:", {s: len(ew[s]) for s in SUBS}, flush=True)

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
    "blocked_with_gap": folds_blocked_gap,
    "contiguous_no_gap": folds_contiguous,
}
out = dict(meta=dict(n=len(SUBS), win=WIN, step=STEP, gap_windows=GAP, gap_TR=GAP*STEP, npc=NPC, alpha=ALPHA))
for nm, fn in SCHEMES.items():
    est = {}
    for s in SUBS:
        X, e = Z[s], ew[s]
        est[s] = oof_custom(X, e, fn(len(e)))
    v = np.array([est[s] for s in SUBS])
    r, p = pearsonr(v, y); sp, spp = spearmanr(v, y)
    rng = np.random.RandomState(_S['subject_seed'])
    perm = np.array([pearsonr(rng.permutation(v), y)[0] for _ in range(_S['permutation_draws_leakage'])])
    loo = np.array([pearsonr(np.delete(v, i), np.delete(y, i))[0] for i in range(len(v))])
    out[nm] = dict(est=est, r=float(r), p=float(p), spearman=float(sp), spearman_p=float(spp),
                   perm_p=float((np.abs(perm) >= abs(r)).mean()),
                   mean_bpce=float(v.mean()), sd_bpce=float(v.std()),
                   loo_all_same_sign=bool(np.all(np.sign(loo) == np.sign(r))))
    print(f"{nm:20s} BPCE={v.mean():+.3f}±{v.std():.3f}  ROR r={r:+.3f} p={p:.4f} perm={out[nm]['perm_p']:.4f}", flush=True)
json.dump(out, open(_os.path.join(_RES, "_bpce_cv_leakage.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
