# -*- coding: utf-8 -*-
"""M4 + M1 + M6: leave-one-subject-out PCA audit, FC+PK discrepancy diagnostic,
and unified multiplicity correction for the primary-protocol family.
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
from scipy.stats import pearsonr, spearmanr, ttest_1samp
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
y = np.array([lor[s] for s in SUBS], float)

raw, good = {}, None
for s in SUBS:
    for run in (2, 3):
        d = pd.read_csv(f"{TS}/{s}_task-imagery_run-{run}.tsv", sep="\t",
                        skiprows=1, header=None).values.astype(float)
        raw[(s, run)] = d
        good = np.isfinite(d).all(0) if good is None else (good & np.isfinite(d).all(0))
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
        fw.append(np.array([np.corrcoef(((d[a:a + WIN] - d[a:a + WIN].mean(0)) /
                                         (d[a:a + WIN].std(0) + 1e-8)), rowvar=False)[iu]
                            for a in starts]))
        yy.append(np.array([np.mean(e[a:a + WIN]) for a in starts]))
        rr.append(np.full(len(starts), run))
        pp.append(np.arange(len(starts), dtype=float))
    fcw[s], ew[s] = np.vstack(fw), np.concatenate(yy)
    run_id[s], win_pos[s] = np.concatenate(rr), np.concatenate(pp)
N = len(ew[SUBS[0]])
bounds = np.linspace(0, N, K + 1).astype(int)
FOLDS = [(np.array([a for a in range(N) if a not in set(np.arange(bounds[f], bounds[f + 1]))
                    and np.min(np.abs(np.arange(bounds[f], bounds[f + 1]) - a)) >= GAP], int),
          np.arange(bounds[f], bounds[f + 1])) for f in range(K)]


def oof_pred(X, e, alpha=ALPHA):
    pred = np.zeros(len(e))
    for tr, te in FOLDS:
        sc = StandardScaler().fit(X[tr])
        pred[te] = Ridge(alpha=alpha).fit(sc.transform(X[tr]), e[tr]).predict(sc.transform(X[te]))
    return pred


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


def metrics(v, yv, n_perm=10000, seed=SEED):
    r, p = pearsonr(v, yv)
    rng = np.random.RandomState(seed)
    perm = np.array([pearsonr(rng.permutation(v), yv)[0] for _ in range(n_perm)])
    loo = np.array([pearsonr(np.delete(v, i), np.delete(yv, i))[0] for i in range(len(v))])
    return dict(r=float(r), p=float(p), perm_p=float((np.abs(perm) >= abs(r)).mean()),
                loo_all_same_sign=bool(np.all(np.sign(loo) == np.sign(r))),
                loo_min=float(loo.min()), loo_max=float(loo.max()))


def summarize(v):
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))


# ---------- M4: shared vs leave-one-subject-out PCA ----------
pool = np.vstack([fcw[s] for s in SUBS])
pca_shared = PCA(n_components=NPC, random_state=SEED).fit(pool)
Z_shared = {s: pca_shared.transform(fcw[s]) for s in SUBS}
score_shared = np.array([pearsonr(oof_pred(Z_shared[s], ew[s]), ew[s])[0] for s in SUBS])
score_loo = np.zeros(len(SUBS))
for i, s in enumerate(SUBS):
    others = np.vstack([fcw[t] for t in SUBS if t != s])
    p_i = PCA(n_components=NPC, random_state=SEED).fit(others)
    score_loo[i] = pearsonr(oof_pred(p_i.transform(fcw[s]), ew[s]), ew[s])[0]
assoc_shared = metrics(score_shared, y)
assoc_loo = metrics(score_loo, y)
diff = score_loo - score_shared
loo_pca = dict(
    meta=dict(n=len(SUBS), npc=NPC, protocol="blocked_zero_overlap_60TR_gap",
              note="For each subject s, a fresh 60-d PCA is fitted on the other 19 subjects' pooled FC windows only, removing cross-subject representation dependence"),
    shared_scores={s: float(score_shared[i]) for i, s in enumerate(SUBS)},
    loo_pca_scores={s: float(score_loo[i]) for i, s in enumerate(SUBS)},
    shared_summary=summarize(score_shared), loo_pca_summary=summarize(score_loo),
    assoc_shared=assoc_shared, assoc_loo_pca=assoc_loo,
    score_agreement=dict(r=float(pearsonr(score_loo, score_shared)[0]),
                         spearman=float(spearmanr(score_loo, score_shared)[0])),
    delta_loo_minus_shared=dict(mean=float(diff.mean()), sd=float(diff.std(ddof=1)),
                                max_abs=float(np.abs(diff).max())))
print("M4 shared", assoc_shared, "loo", assoc_loo, "agree", loo_pca["score_agreement"], flush=True)

# ---------- M1: FC+PK versus PK-only diagnostic ----------
feats_pk, feats_fcpk = {}, {}
for s in SUBS:
    pk = pk_features(s)
    feats_pk[s] = pk
    feats_fcpk[s] = np.column_stack([Z_shared[s], pk])
pred_pk = {s: oof_pred(feats_pk[s], ew[s]) for s in SUBS}
pred_fcpk = {s: oof_pred(feats_fcpk[s], ew[s]) for s in SUBS}
mse_pk = np.array([np.mean((pred_pk[s] - ew[s]) ** 2) for s in SUBS])
mse_fcpk = np.array([np.mean((pred_fcpk[s] - ew[s]) ** 2) for s in SUBS])
d_mse = mse_fcpk - mse_pk
r_pk = np.array([pearsonr(pred_pk[s], ew[s])[0] for s in SUBS])
r_fcpk = np.array([pearsonr(pred_fcpk[s], ew[s])[0] for s in SUBS])
assoc_pk = metrics(r_pk, y, 5000)
assoc_fcpk = metrics(r_fcpk, y, 5000)
# influence: drop each subject and recompute mean delta MSE and ROR r of FC+PK
loo_dmse = np.array([np.delete(d_mse, i).mean() for i in range(len(SUBS))])
loo_ror_fcpk = np.array([pearsonr(np.delete(r_fcpk, i), np.delete(y, i))[0] for i in range(len(SUBS))])
loo_ror_pk = np.array([pearsonr(np.delete(r_pk, i), np.delete(y, i))[0] for i in range(len(SUBS))])
# rank agreement of PK-only vs FC+PK subject-level coupling scores
pred_corr_subj = np.array([pearsonr(pred_pk[s], pred_fcpk[s])[0] for s in SUBS])
fc_pk_diag = dict(
    meta=dict(n=len(SUBS), protocol="blocked_zero_overlap_60TR_gap",
              note="FC+PK minus PK: paired MSE worsens while ROR correlation strengthens"),
    mean_delta_mse=float(d_mse.mean()),
    delta_mse_sd=float(d_mse.std(ddof=1)),
    n_worsened=int((d_mse > 0).sum()),
    paired_dmse_p=float(ttest_1samp(d_mse, 0.0).pvalue),
    assoc_pk=assoc_pk, assoc_fcpk=assoc_fcpk,
    pred_corr_pk_vs_fcpk=dict(mean=float(pred_corr_subj.mean()), min=float(pred_corr_subj.min())),
    rank_corr_scores=dict(r=float(pearsonr(r_pk, r_fcpk)[0]),
                          spearman=float(spearmanr(r_pk, r_fcpk)[0])),
    corr_dmse_with_delta_r=dict(r=float(pearsonr(d_mse, r_fcpk - r_pk)[0]),
                                p=float(pearsonr(d_mse, r_fcpk - r_pk)[1])),
    most_influential_subject=SUBS[int(np.argmax(np.abs(d_mse - d_mse.mean())))],
    drop_one_delta_mse_range=[float(loo_dmse.min()), float(loo_dmse.max())],
    drop_one_ror_fcpk_range=[float(loo_ror_fcpk.min()), float(loo_ror_fcpk.max())],
    drop_one_ror_pk_range=[float(loo_ror_pk.min()), float(loo_ror_pk.max())],
    all_drop_one_fcpk_same_sign=bool(np.all(np.sign(loo_ror_fcpk) == np.sign(assoc_fcpk["r"]))),
    per_subject={s: dict(delta_mse=float(d_mse[i]), r_pk=float(r_pk[i]),
                         r_fcpk=float(r_fcpk[i]), pred_corr=float(pred_corr_subj[i]))
                 for i, s in enumerate(SUBS)})
print("M1 FC+PK diag", fc_pk_diag["mean_delta_mse"], fc_pk_diag["assoc_pk"],
      fc_pk_diag["assoc_fcpk"], fc_pk_diag["rank_corr_scores"], flush=True)

# ---------- M6: unified multiplicity correction for primary-protocol family ----------
err = json.load(open(_os.path.join(_RES, "_bpce_oof_error_metrics.json"), encoding="utf-8"))
inc = json.load(open(_os.path.join(_RES, "_bpce_incremental_controls.json"), encoding="utf-8"))
sb = json.load(open(_os.path.join(_RES, "_bpce_strict_strong_baselines.json"), encoding="utf-8"))


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def holm(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o])
    out = np.empty(n)
    out[o] = np.minimum(adj, 1.0)
    return out


# Pre-specified primary test plus primary-protocol incremental ROR and MSE contrasts
bg = inc["results"]["blocked_with_gap"]
ROR_FAMILY = {
    "primary_BPCE_ROR": bg["FC_only"]["p"],
    "primary_BPCE_ROR_looPCA": assoc_loo["p"],
    "FC+linear_time_ROR": bg["FC+time_linear"]["p"],
    "FC+spline_ROR": bg["FC+time_spline"]["p"],
    "FC+PK_ROR": bg["FC+pk_history"]["p"],
    "FC+spline+PK_ROR": bg["FC+time_spline+pk_history"]["p"],
    "linear_time_only_ROR": bg["time_linear"]["p"],
    "strict_PK_only_ROR": bg["pk_history"]["p"],
    "Lag3_only_ROR": sb["summary"]["Lag3_OOF"]["ror_assoc"]["p"],
}
MSE_FAMILY = {k: v["mse"]["p"] for k, v in err["paired_error"].items()}
MSE_FAMILY.update({("strict_base_" + k): v["p"] for k, v in sb["paired_vs_BPCE"].items()
                   if k not in ("Lag1_OOF", "Lag3_OOF")})


def correct(d):
    keys = list(d.keys())
    p = np.array([d[k] for k in keys])
    q_bh, q_holm = bh(p), holm(p)
    return {k: dict(p=float(p[i]), bh_q=float(q_bh[i]), holm_p=float(q_holm[i]))
            for i, k in enumerate(keys)}


multiplicity = dict(
    meta=dict(primary_test="primary_BPCE_ROR",
              note="Pre-specified primary test = BPCE-ROR correlation under zero-overlap blocked folds with 60-TR gap; BH/Holm applied across the primary-protocol ROR association family and separately across the paired OOF MSE contrast family; legacy random-fold tables are excluded"),
    ror_family=correct(ROR_FAMILY),
    mse_family=correct(MSE_FAMILY))

out = dict(meta=dict(version="v11", runtime_s=round(time.time() - t0, 1)),
           loo_pca=loo_pca, fc_pk_diag=fc_pk_diag, multiplicity=multiplicity)
json.dump(out, open(_os.path.join(_RES, "_bpce_v11_audits.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("CORRECTIONS primary:", multiplicity["ror_family"]["primary_BPCE_ROR"], flush=True)
print("DONE in", out["meta"]["runtime_s"], "s", flush=True)
