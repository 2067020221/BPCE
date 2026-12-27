# -*- coding: utf-8 -*-
"""Fold-protocol audit for the external Jang et al. (2024) Dataset-2 cohort.

Same four fold protocols and GAP=3 windows (60 TR) as the discovery audit,
applied to the external 26-subject estimator-level validation.
"""
import os, sys, json, time, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import pearsonr, t as stats_t
from scipy.io import loadmat
from sklearn.decomposition import IncrementalPCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_D = _CFG["data"]

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(_ROOT, _D["external_dir"])
MAT = os.path.join(_ROOT, _D["external_mat"])
CACHE = os.path.join(EXT, "Dataset2_ESC_beh.npz")
OUT = os.path.join(_ROOT, _CFG["outputs"]["results_dir"], "_bpce_ext_blocked_audit.json")
WIN = _W["length_TR"]
STEP = _W["step_TR"]
GAP = _W["gap_windows"]
NPC = _W["pca_components"]
K = _W["folds"]
ALPHA = _W["ridge_alpha"]
SEED = _W["fold_seed"]
t0 = time.time()

z = np.load(CACHE, allow_pickle=True)
subs, esc_all, tvec = list(z["subjects"]), z["esc"].astype(float), z["t"].astype(float)
m = loadmat(MAT, variable_names=None)
keys = [k for k in m if not k.startswith("__")]
raw = np.asarray(m[keys[0]])
if raw.shape[0] == len(subs):
    BOLD = raw
elif raw.shape[-1] == len(subs):
    BOLD = np.moveaxis(raw, -1, 0)
elif raw.shape[1] == len(subs):
    BOLD = np.moveaxis(raw, 1, 0)
else:
    raise ValueError(f"cannot map subject axis: {raw.shape}")
if BOLD.shape[1] != esc_all.shape[0] and BOLD.shape[2] == esc_all.shape[0]:
    BOLD = np.swapaxes(BOLD, 1, 2)
assert BOLD.shape[0] == len(subs)
T = min(BOLD.shape[1], esc_all.shape[0])
BOLD = BOLD[:, :T, :].astype(np.float32)
esc_all = esc_all[:T, :]
nroi = BOLD.shape[2]
iu = np.triu_indices(nroi, 1)
print("BOLD", BOLD.shape, "T", T, "ROI", nroi, flush=True)

fcw, ew = {}, {}
for k, s in enumerate(subs):
    d = BOLD[k]
    Xw, ew_k = [], []
    for a in range(0, T - WIN + 1, STEP):
        w = d[a:a + WIN]
        if not np.isfinite(w).all():
            continue
        w = (w - w.mean(0)) / (w.std(0) + 1e-8)
        Xw.append(np.corrcoef(w, rowvar=False)[iu])
        ew_k.append(float(np.mean(esc_all[a:a + WIN, k])))
    fcw[s] = np.asarray(Xw, dtype=np.float32)
    ew[s] = np.asarray(ew_k, dtype=float)
ipca = IncrementalPCA(n_components=NPC, batch_size=128)
for s in subs:
    ipca.partial_fit(fcw[s])
Z = {s: ipca.transform(fcw[s]) for s in subs}
print("PCA done", round(time.time() - t0), "s; windows", {s: len(ew[s]) for s in subs}, flush=True)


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
max_esc = np.array([esc_all[:, k].max() for k in range(len(subs))])
rng = np.random.RandomState(SEED)
out = dict(meta=dict(cohort="Jang2024_Dataset2", n=len(subs), T=T, roi=nroi,
                     win=WIN, step=STEP, gap_windows=GAP, gap_TR=GAP * STEP,
                     npc=NPC, k=K, alpha=ALPHA, seed=SEED,
                     windows_per_subject={s: len(ew[s]) for s in subs}))
for nm, fn in SCHEMES.items():
    est = {s: oof_custom(Z[s], ew[s], fn(len(ew[s]))) for s in subs}
    v = np.array([est[s] for s in subs])
    t_stat = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v))))
    signs = rng.choice([-1.0, 1.0], size=(_S["signflip_draws_external"], len(v)))
    perm_means = (signs * v).mean(axis=1)
    perm_p = float((np.abs(perm_means) >= abs(v.mean())).mean())
    r, rp = pearsonr(v, max_esc)
    pr = np.array([pearsonr(rng.permutation(v), max_esc)[0] for _ in range(_S["permutation_draws_discovery"])])
    out[nm] = dict(est=est, mean=float(v.mean()), sd=float(v.std(ddof=1)),
                   t=t_stat, p_vs_zero=float(2 * stats_t.sf(abs(t_stat), len(v) - 1)), perm_p=perm_p,
                   frac_positive=float((v > 0).mean()),
                   max_esc_r=float(r), max_esc_p=float(rp),
                   max_esc_perm_p=float((np.abs(pr) >= abs(r)).mean()))
    print(f"{nm:20s} BPCE={v.mean():+.3f}±{v.std(ddof=1):.3f} t={t_stat:+.2f} "
          f"p={p:.2e} signflip={perm_p:.4f} maxESC r={r:+.3f} p={p:.4f}", flush=True)

shifts = [0, 20, 40, 60, 120]
shift_curve = {str(sh): float(np.mean([oof_custom(Z[s], np.roll(ew[s], sh), folds_random(len(ew[s])))
                                       for s in subs])) for sh in shifts}
out["shift_curve"] = shift_curve
out["shift_drop"] = float(shift_curve["0"] - np.mean([shift_curve[str(s)] for s in shifts[1:]]))
print("shift curve:", {k: round(v, 3) for k, v in shift_curve.items()},
      "shift_drop=", round(out["shift_drop"], 4), flush=True)
out["runtime_s"] = float(time.time() - t0)
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("SAVED", OUT, round(out["runtime_s"], 1), "s", flush=True)
