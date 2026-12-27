# -*- coding: utf-8 -*-
"""Key strong-baseline comparison under the PRIMARY strict blocked+60TR-gap protocol.

Uses the identical 60-d shared PC scores, window-mean ESC and the identical
zero-overlap five-block folds (60-TR purge gap) as the main BPCE analysis.
All tuned baselines select hyperparameters INSIDE each training fold by
blocked inner CV with a purge gap (no random KFold, no test-fold contact).

Outputs per-subject OOF r, MSE, R2, ROR association of the OOF-r scalar, and
paired OOF MSE differences against fixed-alpha BPCE with subject-level
bootstrap 95% CIs.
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
from scipy import stats
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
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
fcw, ew = {}, {}
for s in SUBS:
    fw, yy = [], []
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
    fcw[s] = np.vstack(fw)
    ew[s] = np.concatenate(yy)

N = len(ew[SUBS[0]])
pool = np.vstack([fcw[s] for s in SUBS])
pca = PCA(n_components=NPC, random_state=SEED).fit(pool)
Z = {s: pca.transform(fcw[s]) for s in SUBS}

bounds = np.linspace(0, N, K + 1).astype(int)
FOLDS = []
for f in range(K):
    te = np.arange(bounds[f], bounds[f + 1])
    tr = np.array([a for a in range(N) if a not in set(te) and
                   np.min(np.abs(te - a)) >= GAP], int)
    FOLDS.append((tr, te))


def inner_folds(tr, gap=GAP, k=4):
    tr = np.asarray(tr, int)
    b = np.linspace(0, len(tr), k + 1).astype(int)
    out = []
    for f in range(k):
        iv = tr[b[f]:b[f + 1]]
        lo, hi = iv[0], iv[-1]
        it = np.array([a for a in tr if a < lo - gap or a > hi + gap], int)
        if len(it) >= 20 and len(iv) >= 4:
            out.append((it, iv))
    return out


def safe_corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(pearsonr(a, b)[0])


def fit_predict(X, e, tr, te, method, param=None):
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    etr = e[tr]
    if method in ("BPCE", "BPCE_tuned"):
        a = ALPHA if param is None else param
        return Ridge(alpha=a).fit(Xtr, etr).predict(Xte)
    if method == "PLS_OOF":
        nc = 2 if param is None else param
        return PLSRegression(n_components=nc).fit(Xtr, etr).predict(Xte).ravel()
    if method == "rCCA_OOF":
        lam = 100.0 if param is None else param
        emu, esd = etr.mean(), etr.std() + 1e-8
        G = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
        w = np.linalg.solve(G, Xtr.T @ ((etr - emu) / esd))
        return emu + esd * (Xte @ w)
    if method == "KRR_OOF":
        gamma, a = (0.01 / Xtr.shape[1], 10.0) if param is None else param
        return KernelRidge(kernel="rbf", gamma=gamma, alpha=a).fit(Xtr, etr).predict(Xte)
    raise ValueError(method)


CANDIDATES = {
    "BPCE_tuned": (1.0, 10.0, 100.0, 1000.0, 10000.0),
    "PLS_OOF": (1, 2, 3, 4, 5),
    "rCCA_OOF": (1.0, 10.0, 100.0, 1000.0, 10000.0),
    "KRR_OOF": tuple((g / NPC, a) for g in (0.001, 0.01, 0.1) for a in (1.0, 10.0, 100.0)),
}


def select_param(X, e, tr, method):
    inner = inner_folds(tr)
    best = (np.inf, None)
    for p in CANDIDATES[method]:
        pr = np.zeros(len(tr))
        pos = {a: i for i, a in enumerate(tr)}
        for it, iv in inner:
            pr[[pos[a] for a in iv]] = fit_predict(X, e, it, iv, method, p)
        mse = float(np.mean((pr - e[tr]) ** 2))
        if mse < best[0]:
            best = (mse, p)
    return best[1]


def oof_method(X, e, method, extra_gap=0):
    pred = np.zeros(len(e))
    chosen = []
    for tr, te in FOLDS:
        if extra_gap > 0:
            M = len(e)
            te = np.array([a for a in te if a < M], int)
            tr = np.array([a for a in tr if a < M], int)
            lo, hi = te[0], te[-1]
            tr = np.array([a for a in tr if a < lo - (extra_gap - GAP) or
                           a > hi + (extra_gap - GAP)], int)
        p = select_param(X, e, tr, method) if method in CANDIDATES else None
        chosen.append(str(p))
        pred[te] = fit_predict(X, e, tr, te, method, p)
    return pred, chosen


def err_metrics(pred, e):
    mse = float(np.mean((pred - e) ** 2))
    r2 = float(1 - np.sum((pred - e) ** 2) / np.sum((e - e.mean()) ** 2))
    r = safe_corr(pred, e)
    return dict(mse=mse, rmse=float(np.sqrt(mse)), r2=r2, r=r)


METHODS = ["BPCE", "BPCE_tuned", "PLS_OOF", "rCCA_OOF", "KRR_OOF", "Lag1_OOF", "Lag3_OOF"]
PRED, PARAMS, EVAL = {}, {}, {}
for m in METHODS:
    PRED[m], PARAMS[m], EVAL[m] = {}, {}, {}
    for s in SUBS:
        if m.startswith("Lag"):
            lag = int(m[3])
            Xm, em = Z[s][:-lag], ew[s][lag:]
            pr, ch = oof_method(Xm, em, "BPCE", extra_gap=lag + 1)
        else:
            Xm, em = Z[s], ew[s]
            pr, ch = oof_method(Xm, em, m)
        PRED[m][s], PARAMS[m][s], EVAL[m][s] = pr, ch, em

per_subject = {m: {s: err_metrics(PRED[m][s], EVAL[m][s]) for s in SUBS} for m in METHODS}
y_ror = np.array([float(lor[s]) for s in SUBS])
rng = np.random.RandomState(SEED)


def assoc(vals, y, n_perm=5000):
    r, p = pearsonr(vals, y)
    perm = np.array([pearsonr(rng.permutation(np.asarray(vals, float)), y)[0]
                     for _ in range(n_perm)])
    return dict(r=float(r), p=float(p), perm_p=float((np.abs(perm) >= abs(r)).mean()))


summary = {}
for m in METHODS:
    arr = {k: np.array([per_subject[m][s][k] for s in SUBS])
           for k in ("mse", "rmse", "r2", "r")}
    summary[m] = {
        "mse": dict(mean=float(arr["mse"].mean()), sd=float(arr["mse"].std(ddof=1))),
        "r2": dict(mean=float(arr["r2"].mean()), sd=float(arr["r2"].std(ddof=1))),
        "oof_r": dict(mean=float(arr["r"].mean()), sd=float(arr["r"].std(ddof=1))),
        "ror_assoc": assoc(arr["r"], y_ror),
    }

paired = {}
for m in METHODS[1:]:
    d = np.array([float(np.mean((PRED[m][s] - EVAL[m][s]) ** 2) -
                        np.mean((PRED["BPCE"][s][:len(PRED[m][s])] -
                                 EVAL[m][s]) ** 2)) for s in SUBS])
    tstat, p = stats.ttest_1samp(d, 0.0)
    boots = np.array([np.mean(d[rng.randint(0, len(d), len(d))]) for _ in range(3000)])
    paired[m] = dict(delta_mse=float(d.mean()),
                     ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     t=float(tstat), p=float(p), improved=int((d < 0).sum()), n=len(d))

out = dict(
    meta=dict(protocol="blocked_zero_overlap_60TR_gap", n=len(SUBS), windows=N,
              win=WIN, step=STEP, gap_TR=GAP * STEP, npc=NPC, alpha=ALPHA, k=K,
              seed=SEED,
              inner_cv="4 contiguous blocked folds with 3-window purge gap",
              inner_criterion="inner OOF MSE minimization (within training fold only)",
              lag_extra_purge="lag baselines use purge gap >= lag+1 windows to avoid target-label overlap",
              note="OOF r is the subject-level scalar; incremental predictive performance is judged by paired OOF MSE."),
    per_subject=per_subject, summary=summary, paired_vs_BPCE=paired,
    selected_params={m: sorted({str(v) for s in SUBS for v in PARAMS[m][s]}) for m in METHODS},
    elapsed_sec=round(time.time() - t0, 2))
path = _os.path.join(_RES, "_bpce_strict_strong_baselines.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("WROTE", path, "elapsed", out["elapsed_sec"])
for m in METHODS:
    s = summary[m]
    print(f"{m:12s} MSE={s['mse']['mean']:.3f}+-{s['mse']['sd']:.3f} "
          f"R2={s['r2']['mean']:+.3f} r={s['oof_r']['mean']:+.3f} "
          f"ROR r={s['ror_assoc']['r']:+.3f} p={s['ror_assoc']['p']:.4f} perm={s['ror_assoc']['perm_p']:.4f} "
          f"dMSE={paired.get(m, {}).get('delta_mse', 0.0):+.3f}")
