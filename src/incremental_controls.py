# -*- coding: utf-8 -*-
"""Incremental-information controls and theoretical-audit diagnostics.

Compares FC-only BPCE with linear/spline time-index and strictly causal,
zero-overlap PK-history controls under the same out-of-fold ridge protocol
and fold assignments (a deprecated overlapping index-lag definition is
retained only to document target leakage),
and estimates effective degrees of freedom (D_eff), effective window count
(T_eff), and a training-fold-only PCA sensitivity check.
"""
import os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config

import numpy as np, pandas as pd
from scipy.stats import pearsonr, t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_D = _CFG["data"]
_INC = _CFG["incremental_controls"]
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RES = os.path.join(_ROOT, _CFG["outputs"]["results_dir"])

BASE = os.path.join(_ROOT, "data", "data_anes")
ESC = os.path.join(BASE, "esc")
TS = os.path.join(BASE, "ts", _D["discovery_parcellations"]["primary_156"])
WIN = _W["length_TR"]
STEP = _W["step_TR"]
GAP = _W["gap_windows"]
NPC = _W["pca_components"]
ALPHA = _W["ridge_alpha"]
K = _W["folds"]
SEED = _W["fold_seed"]
N_PERM = _INC["permutation_draws"]
N_BOOT = _INC["bootstrap_draws"]
NKNOT = _INC["time_spline_knots"]
NLPK = _INC["pk_history_lags"]
PKBLOCK = _INC["pk_history_block_TR"]
PK30L = _INC["pk_strict30_lags"]
PK30B = _INC["pk_strict30_block_TR"]

t0 = time.time()
lor = {}
with open(os.path.join(BASE, "LOR_ROR_Timing.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ro = r["ROR time (TR in task3)"].strip()
        lor[r["Subject"].strip()] = int(ro) if ro.lstrip("-").isdigit() else None
SUBS = sorted([s for s in lor if lor[s] is not None and
               all(os.path.exists(f"{TS}/{s}_task-imagery_run-{k}.tsv") and
                   os.path.exists(f"{ESC}/{s}_task{k}_ESC.1D") for k in (2, 3))])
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
print("n=", len(SUBS), "windows/subject:", N, flush=True)


def time_features(s, kind):
    u = win_pos[s] / max(N - 1, 1)
    if kind == "linear":
        return np.column_stack([u])
    # Truncated cubic power basis over [0, 1] with NKNOT equally spaced knots,
    # plus intercept, linear term and a run-3 indicator (no B-spline refitting).
    knots = np.linspace(0.0, 1.0, NKNOT)
    B = np.zeros((N, len(knots) + 2))
    B[:, 0] = 1.0
    B[:, 1] = u
    for j in range(2, len(knots) + 2):
        k = knots[j - 2]
        B[:, j] = np.maximum(0.0, u - k) ** 3
    return np.column_stack([B, (run_id[s] == 3).astype(float)])


def esc_block_mean(e, a, length):
    """Mean of ESC over [a, a+length), clipped at the run start for early windows."""
    lo = max(0, a)
    hi = max(lo + 1, min(len(e), a + length))
    return float(e[lo:hi].mean())


def pk_features(s, block=PKBLOCK, nlags=NLPK):
    """Strictly causal PK history: non-overlapping blocks ending before target start.

    The target window at index j within a run begins at TR a_j = j*STEP.  The
    L-th history block covers [a_j - L*block, a_j - (L-1)*block), sharing zero
    TR with the target.  Index-lagged history leaked 40/20 TR at lags 1/2.
    """
    out = np.zeros((N, nlags), float)
    for run in (2, 3):
        pos = np.where(run_id[s] == run)[0]
        er = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
        for j, gidx in enumerate(pos):
            a = j * STEP
            for L in range(1, nlags + 1):
                out[gidx, L - 1] = esc_block_mean(er, a - L * block, block)
    return out


def pk_features_overlap_legacy(s, nlags=NLPK):
    """Deprecated window-index lags, retained only to document target overlap."""
    e = ew[s]
    out = np.zeros((N, nlags), float)
    for run in (2, 3):
        pos = np.where(run_id[s] == run)[0]
        er = e[pos]
        for j, gidx in enumerate(pos):
            for L in range(1, nlags + 1):
                out[gidx, L - 1] = er[j - L] if j - L >= 0 else er[0]
    return out


FEATS = {}
for s in SUBS:
    tl = time_features(s, "linear")
    ts_ = time_features(s, "spline")
    pk = pk_features(s, block=PKBLOCK, nlags=NLPK)
    pk30 = pk_features(s, block=PK30B, nlags=PK30L)
    pko = pk_features_overlap_legacy(s, nlags=NLPK)
    FEATS[s] = {
        "FC_only": Z[s],
        "time_linear": tl,
        "time_spline": ts_,
        "pk_history": pk,
        "pk_history_strict30": pk30,
        "pk_history_overlap_legacy": pko,
        "time_spline+pk_history": np.column_stack([ts_, pk]),
        "FC+time_linear": np.column_stack([Z[s], tl]),
        "FC+time_spline": np.column_stack([Z[s], ts_]),
        "FC+pk_history": np.column_stack([Z[s], pk]),
        "FC+pk_history_strict30": np.column_stack([Z[s], pk30]),
        "FC+pk_history_overlap_legacy": np.column_stack([Z[s], pko]),
        "FC+time_spline+pk_history": np.column_stack([Z[s], ts_, pk]),
    }
MODELS = list(FEATS[SUBS[0]].keys())


def folds_random(n, seed=SEED):
    return list(KFold(K, shuffle=True, random_state=seed).split(np.arange(n)))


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


def oof_ridge(X, e, folds, return_pred=False, return_deff=False):
    pred = np.zeros(len(e))
    deff = []
    for tr, te in folds:
        tr = np.asarray(tr, int); te = np.asarray(te, int)
        sc = StandardScaler().fit(X[tr])
        Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])
        A = Xtr.T @ Xtr
        deff.append(float(np.trace(A @ np.linalg.inv(A + ALPHA * np.eye(A.shape[0])))))
        pred[te] = Ridge(alpha=ALPHA).fit(Xtr, e[tr]).predict(Xte)
    r = float(pearsonr(pred, e)[0])
    if return_pred:
        return r, pred, float(np.mean(deff))
    return r


def partial_corr(x, y, C):
    n = len(y)
    M = np.column_stack([np.ones(n), C])
    rx = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
    ry = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    r = float(pearsonr(rx, ry)[0])
    df = n - 2 - (C.shape[1] if C.ndim == 2 else 1)
    t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    return r, float(2 * tdist.sf(abs(t), df)), int(df)


def assoc(v):
    r, p = pearsonr(v, y)
    rng = np.random.RandomState(SEED)
    vp = np.array([rng.permutation(v) for _ in range(N_PERM)])
    vp = vp - vp.mean(axis=1, keepdims=True)
    yc = y - y.mean()
    perm = (vp @ yc) / (np.linalg.norm(vp, axis=1) * np.linalg.norm(yc) + 1e-15)
    loo = np.array([pearsonr(np.delete(v, i), np.delete(y, i))[0] for i in range(len(v))])
    return dict(r=float(r), p=float(p), perm_p=float((np.abs(perm) >= abs(r)).mean()),
                mean=float(v.mean()), sd=float(v.std(ddof=1)),
                loo_all_same_sign=bool(np.all(np.sign(loo) == np.sign(r))))


SCHEMES = {
    "blocked_with_gap": folds_blocked_gap(N),
    "contiguous_no_gap": folds_contiguous(N),
    "random_kfold_main": folds_random(N),
}
out = dict(meta=dict(window_set="task2+3", n=len(SUBS), win=WIN, step=STEP,
                     gap_windows=GAP, gap_TR=GAP * STEP, npc=NPC, alpha=ALPHA,
                     k=K, seed=SEED, windows_per_subject=N,
                     spline_knots=NKNOT, pk_lags=NLPK, pk_block_TR=PKBLOCK,
                     pk_strict30_lags=PK30L, pk_strict30_block_TR=PK30B,
                     legacy_pk_overlap_TR={1: WIN - STEP, 2: WIN - 2 * STEP, 3: 0, 4: 0}))
out["results"] = {}
deff_vals = []
for scheme, folds in SCHEMES.items():
    block = {}
    for m in MODELS:
        vals = {}
        for s in SUBS:
            if m == "FC_only":
                res = oof_ridge(FEATS[s][m], ew[s], folds,
                                return_pred=(scheme == "blocked_with_gap"), return_deff=True)
                vals[s], pred, d_eff = res[0], res[1], res[2]
                deff_vals.append(d_eff)
                if scheme == "blocked_with_gap":
                    out.setdefault("pred_bpce_blocked", {})[s] = pred.tolist()
                    out.setdefault("resid_bpce_blocked", {})[s] = (ew[s] - pred).tolist()
            else:
                vals[s] = oof_ridge(FEATS[s][m], ew[s], folds)
        v = np.array([vals[s] for s in SUBS])
        t_stat = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        block[m] = dict(est=vals, one_sample_t=float(t_stat),
                        one_sample_p=float(2 * tdist.sf(abs(t_stat), len(v) - 1)),
                        **assoc(v))
        print(f"{scheme:20s} {m:28s} r_ESC={v.mean():+.3f}±{v.std(ddof=1):.3f} "
              f"ROR r={block[m]['r']:+.3f} p={block[m]['p']:.4f}", flush=True)
    out["results"][scheme] = block
out["deff_mean"] = float(np.mean(deff_vals))


def paired_inc(a, b):
    d = np.array([out["results"]["blocked_with_gap"][a]["est"][s] -
                  out["results"]["blocked_with_gap"][b]["est"][s] for s in SUBS])
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rng = np.random.RandomState(SEED)
    boot = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean_delta=float(d.mean()), sd_delta=float(d.std(ddof=1)),
                t=float(t), p=float(2 * tdist.sf(abs(t), len(d) - 1)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                n_positive=int((d > 0).sum()))


out["nested_increments_blocked"] = {
    "FC+time_linear - time_linear": paired_inc("FC+time_linear", "time_linear"),
    "FC+time_spline - time_spline": paired_inc("FC+time_spline", "time_spline"),
    "FC+pk_history - pk_history": paired_inc("FC+pk_history", "pk_history"),
    "FC+pk_history_strict30 - pk_history_strict30":
        paired_inc("FC+pk_history_strict30", "pk_history_strict30"),
    "FC+pk_history_overlap_legacy - pk_history_overlap_legacy":
        paired_inc("FC+pk_history_overlap_legacy", "pk_history_overlap_legacy"),
    "FC+time_spline+pk_history - time_spline+pk_history":
        paired_inc("FC+time_spline+pk_history", "time_spline+pk_history"),
    "FC_only - time_spline": paired_inc("FC_only", "time_spline"),
    "FC_only - pk_history": paired_inc("FC_only", "pk_history"),
}

bg = out["results"]["blocked_with_gap"]
bpce_v = np.array([bg["FC_only"]["est"][s] for s in SUBS])
out["partial_bpce_ror"] = {}
for nm, ctrl in [
    ("time_linear", ["time_linear"]),
    ("time_spline", ["time_spline"]),
    ("pk_history", ["pk_history"]),
    ("pk_history_strict30", ["pk_history_strict30"]),
    ("pk_history_overlap_legacy", ["pk_history_overlap_legacy"]),
    ("time_spline+pk_history", ["time_spline", "pk_history"]),
    ("time_linear+pk_history", ["time_linear", "pk_history"]),
]:
    C = np.column_stack([np.array([bg[c]["est"][s] for s in SUBS]) for c in ctrl])
    r, p, df = partial_corr(bpce_v, y, C)
    out["partial_bpce_ror"][nm] = dict(r=r, p=p, df=df, controls=ctrl)


def teff_lrv(x, max_lag=None):
    x = np.asarray(x, float); x = x - x.mean()
    n = len(x)
    g0 = float(np.dot(x, x) / n)
    H = max_lag if max_lag is not None else int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    lr = g0
    for h in range(1, H + 1):
        gh = float(np.dot(x[h:], x[:-h]) / n)
        lr += 2.0 * (1.0 - h / (H + 1.0)) * gh
    lr = max(lr, g0 * 0.05)
    phi1 = float(np.dot(x[1:], x[:-1]) / np.dot(x[:-1], x[:-1]))
    return dict(n=n, max_lag=H, phi1=phi1, T_eff=float(n * g0 / lr))


out["teff"] = {
    "oof_residual": {s: teff_lrv(np.array(out["resid_bpce_blocked"][s])) for s in SUBS},
    "window_esc": {s: teff_lrv(ew[s]) for s in SUBS},
    "window_pc1": {s: teff_lrv(Z[s][:, 0]) for s in SUBS},
}
for k in ["oof_residual", "window_esc", "window_pc1"]:
    d = out["teff"][k]
    v = np.array([x["T_eff"] for x in d.values()])
    ph = np.array([x["phi1"] for x in d.values()])
    out["teff"][k + "_summary"] = dict(T_eff_mean=float(v.mean()), T_eff_median=float(np.median(v)),
                                       T_eff_min=float(v.min()), T_eff_max=float(v.max()),
                                       phi1_mean=float(ph.mean()), ratio=float((v / N).mean()))

# Strict training-fold-only PCA under blocked+gap (transductive-basis audit)
folds = SCHEMES["blocked_with_gap"]
pred_local = {}
for f, (tr, te) in enumerate(folds):
    tr = np.asarray(tr, int); te = np.asarray(te, int)
    local_pca = PCA(n_components=NPC, random_state=SEED).fit(pool[tr])
    for s in SUBS:
        ztr = local_pca.transform(fcw[s][tr])
        zte = local_pca.transform(fcw[s][te])
        sc = StandardScaler().fit(ztr)
        pred_local.setdefault(s, np.zeros(N))[te] = Ridge(alpha=ALPHA).fit(
            sc.transform(ztr), ew[s][tr]).predict(sc.transform(zte))
local_v = np.array([float(pearsonr(pred_local[s], ew[s])[0]) for s in SUBS])
out["fold_local_pca_blocked"] = dict(
    est={s: float(pearsonr(pred_local[s], ew[s])[0]) for s in SUBS},
    **assoc(local_v),
    delta_vs_pooled_pca=float(local_v.mean() - bg["FC_only"]["mean"]))

# Optional BH-FDR on the 45-config sensitivity grid if the supplementary JSON exists
suite_path = os.path.join(_RES, "_bpce_clinical_suite.json")
if os.path.exists(suite_path):
    suite = json.load(open(suite_path, encoding="utf-8"))
    grid = suite["A1_sensitivity"]["grid"]
    ps = np.array([g["p"] for g in grid])
    o = np.argsort(ps); m = len(ps)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((ps[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out["param_sensitivity_fdr"] = dict(
        n_configs=m, n_raw_p_lt_05=int((ps < 0.05).sum()),
        n_bh_q_lt_05=int((q < 0.05).sum()), n_bh_q_lt_10=int((q < 0.10).sum()),
        min_q=float(q.min()), max_q=float(q.max()),
        all_negative=bool(all(g["r"] < 0 for g in grid)),
        q_by_config=[dict(win=g["win"], step=g["step"], npc=g["npc"],
                          alpha=g["alpha"], r=g["r"], p=g["p"], q=float(qi))
                     for g, qi in zip(grid, q)])
else:
    out["param_sensitivity_fdr"] = "requires supplementary _bpce_clinical_suite.json"

out["runtime_s"] = float(time.time() - t0)
json.dump(out, open(os.path.join(_RES, "_bpce_incremental_controls.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("SAVED in", round(out["runtime_s"], 1), "s", flush=True)
