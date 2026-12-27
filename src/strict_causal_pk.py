# -*- coding: utf-8 -*-
"""Strictly causal pharmacokinetic-history controls for BPCE incremental analysis.

A sliding window of length WIN=60 TR with STEP=20 TR overlaps the current target
window by WIN - L*STEP TR for index-lag L.  Consequently the earlier
``pk_features`` (lags 1..4 in window index) leaked current-target ESC observations
into the "history" regressor (40 TR at L=1, 20 TR at L=2).  This script replaces
it with non-overlapping history blocks that END before the current target window
BEGINS, and compares both definitions under the identical blocked+gap protocol.
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_W = _CFG["windows"]
_INC = _CFG["incremental_controls"]
_D = _CFG["data"]
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, _CFG["outputs"]["results_dir"])
import numpy as np, pandas as pd
from scipy.stats import pearsonr, t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

BASE = _os.path.join(_ROOT, "data", "data_anes")
ESC = _os.path.join(BASE, "esc")
TS = _os.path.join(BASE, "ts", _D["discovery_parcellations"]["primary_156"])
WIN = _W["length_TR"]
STEP = _W["step_TR"]
GAP = _W["gap_windows"]
NPC = _W["pca_components"]
ALPHA = _W["ridge_alpha"]
K = _W["folds"]
SEED = _W["fold_seed"]
NLPK = _INC["pk_history_lags"]
PKBLOCK = _INC["pk_history_block_TR"]
PK30L = _INC["pk_strict30_lags"]
PK30B = _INC["pk_strict30_block_TR"]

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
    knots = np.linspace(0.0, 1.0, 8)
    B = np.zeros((N, len(knots) + 2))
    B[:, 0] = 1.0
    B[:, 1] = u
    for j in range(2, len(knots) + 2):
        k = knots[j - 2]
        B[:, j] = np.maximum(0.0, u - k) ** 3
    return np.column_stack([B, (run_id[s] == 3).astype(float)])


def esc_block_mean(e, a, length):
    """Mean of ESC over [a, a+length); clipped at the run start for early windows."""
    lo = max(0, a)
    hi = max(lo + 1, min(len(e), a + length))
    return float(e[lo:hi].mean())


def pk_features_strict(s, block=WIN, nlags=4):
    """Non-overlapping history blocks ending strictly before the target window start.

    Current target window for window j in a run starts at TR a_j = j * STEP.
    The L-th causal history block covers [a_j - L*block, a_j - (L-1)*block),
    so its end a_j - (L-1)*block <= a_j and it shares zero TR with the target.
    """
    out = np.zeros((N, nlags), float)
    for run in (2, 3):
        m = np.where(run_id[s] == run)[0]
        er = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
        for j, gidx in enumerate(m):
            a = j * STEP
            for L in range(1, nlags + 1):
                out[gidx, L - 1] = esc_block_mean(er, a - L * block, block)
    return out


def pk_features_index_lag(s, nlags=4):
    """Legacy definition retained only to document the target-overlap leakage."""
    e = ew[s]
    out = np.zeros((N, nlags), float)
    for run in (2, 3):
        m = np.where(run_id[s] == run)[0]
        er = e[m]
        for j, gidx in enumerate(m):
            for L in range(1, nlags + 1):
                out[gidx, L - 1] = er[j - L] if j - L >= 0 else er[0]
    return out


FEATS = {}
for s in SUBS:
    tl = time_features(s, "linear")
    ts_ = time_features(s, "spline")
    pk_s = pk_features_strict(s, block=PKBLOCK, nlags=NLPK)
    pk_s30 = pk_features_strict(s, block=PK30B, nlags=PK30L)
    pk_o = pk_features_index_lag(s, nlags=NLPK)
    FEATS[s] = {
        "FC_only": Z[s],
        "time_linear": tl,
        "time_spline": ts_,
        "pk_history_strict": pk_s,
        "pk_history_strict30": pk_s30,
        "pk_history_overlap_legacy": pk_o,
        "time_spline+pk_strict": np.column_stack([ts_, pk_s]),
        "FC+time_linear": np.column_stack([Z[s], tl]),
        "FC+time_spline": np.column_stack([Z[s], ts_]),
        "FC+pk_strict": np.column_stack([Z[s], pk_s]),
        "FC+pk_strict30": np.column_stack([Z[s], pk_s30]),
        "FC+pk_overlap_legacy": np.column_stack([Z[s], pk_o]),
        "FC+time_spline+pk_strict": np.column_stack([Z[s], ts_, pk_s]),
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


def oof_ridge(X, e, folds):
    pred = np.zeros(len(e))
    for tr, te in folds:
        tr = np.asarray(tr, int); te = np.asarray(te, int)
        sc = StandardScaler().fit(X[tr])
        pred[te] = Ridge(alpha=ALPHA).fit(sc.transform(X[tr]), e[tr]).predict(sc.transform(X[te]))
    return float(pearsonr(pred, e)[0])


def partial_corr(x, y, C):
    n = len(y)
    M = np.column_stack([np.ones(n), C])
    rx = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
    ry = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    r = float(pearsonr(rx, ry)[0])
    df = n - 2 - C.shape[1]
    t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    return r, float(2 * tdist.sf(abs(t), df)), int(df)


def assoc(v):
    r, p = pearsonr(v, y)
    rng = np.random.RandomState(SEED)
    vp = np.array([rng.permutation(v) for _ in range(10000)])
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
                     strict_pk_blocks=4, strict_pk_block_TR=WIN,
                     strict_pk30_blocks=8, strict_pk30_block_TR=30,
                     legacy_pk_overlap_TR={1: WIN - STEP, 2: WIN - 2 * STEP, 3: 0, 4: 0}))
out["results"] = {}
for scheme, folds in SCHEMES.items():
    block = {}
    for m in MODELS:
        vals = {s: oof_ridge(FEATS[s][m], ew[s], folds) for s in SUBS}
        v = np.array([vals[s] for s in SUBS])
        t_stat = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        block[m] = dict(est=vals, one_sample_t=float(t_stat),
                        one_sample_p=float(2 * tdist.sf(abs(t_stat), len(v) - 1)),
                        **assoc(v))
        print(f"{scheme:20s} {m:30s} r_ESC={v.mean():+.3f}±{v.std(ddof=1):.3f} "
              f"ROR r={block[m]['r']:+.3f} p={block[m]['p']:.4f}", flush=True)
    out["results"][scheme] = block

bg = out["results"]["blocked_with_gap"]


def paired_inc(a, b):
    d = np.array([bg[a]["est"][s] - bg[b]["est"][s] for s in SUBS])
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rng = np.random.RandomState(SEED)
    boot = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(3000)])
    return dict(mean_delta=float(d.mean()), sd_delta=float(d.std(ddof=1)),
                t=float(t), p=float(2 * tdist.sf(abs(t), len(d) - 1)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                n_positive=int((d > 0).sum()))


out["nested_increments_blocked"] = {
    "FC+pk_strict - pk_history_strict": paired_inc("FC+pk_strict", "pk_history_strict"),
    "FC+pk_strict30 - pk_history_strict30": paired_inc("FC+pk_strict30", "pk_history_strict30"),
    "FC+pk_overlap_legacy - pk_history_overlap_legacy":
        paired_inc("FC+pk_overlap_legacy", "pk_history_overlap_legacy"),
    "FC+time_spline+pk_strict - time_spline+pk_strict":
        paired_inc("FC+time_spline+pk_strict", "time_spline+pk_strict"),
    "FC+time_linear - time_linear": paired_inc("FC+time_linear", "time_linear"),
    "FC+time_spline - time_spline": paired_inc("FC+time_spline", "time_spline"),
    "FC_only - pk_history_strict": paired_inc("FC_only", "pk_history_strict"),
    "FC_only - pk_history_overlap_legacy": paired_inc("FC_only", "pk_history_overlap_legacy"),
}
for k, v in out["nested_increments_blocked"].items():
    print("INC", k, f"d={v['mean_delta']:+.3f} p={v['p']:.4g}", flush=True)

bpce_v = np.array([bg["FC_only"]["est"][s] for s in SUBS])
out["partial_bpce_ror"] = {}
for nm, ctrl in [
    ("time_linear", ["time_linear"]),
    ("time_spline", ["time_spline"]),
    ("pk_history_strict", ["pk_history_strict"]),
    ("pk_history_strict30", ["pk_history_strict30"]),
    ("pk_history_overlap_legacy", ["pk_history_overlap_legacy"]),
    ("time_spline+pk_strict", ["time_spline", "pk_history_strict"]),
    ("time_linear+pk_strict", ["time_linear", "pk_history_strict"]),
]:
    C = np.column_stack([np.array([bg[c]["est"][s] for s in SUBS]) for c in ctrl])
    r, p, df = partial_corr(bpce_v, y, C)
    out["partial_bpce_ror"][nm] = dict(r=r, p=p, df=df, controls=ctrl)
    print(f"PARTIAL {nm:30s} r={r:+.3f} p={p:.4f} df={df}", flush=True)

out["runtime_s"] = float(time.time() - t0)
json.dump(out, open(_os.path.join(_RES, "_bpce_strict_causal_pk.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("SAVED in", round(out["runtime_s"], 1), "s", flush=True)
