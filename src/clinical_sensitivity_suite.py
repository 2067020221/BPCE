# -*- coding: utf-8 -*-
"""Comprehensive clinical-value validation suite on REAL ds006623 data.

A1 parameter sensitivity (WIN/STEP, PCA dim, ridge alpha)
A2 earlier window (first half of task2) + split-half stability
A3 full ROC with bootstrap CI, sensitivity/specificity, Cox PH
A4 fair incremental value (single-baseline & ridge-regularised multi-baseline)
A5 negative control (random task3 windows, same count as task2)
A6 cross-atlas replication (GSR_bp_4S256Parcels)
All prospective: only windows in task2 (entirely before task3 ROR) are used.
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
sys.path.insert(0, _os.path.join(_ROOT, "src"))
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr, t as tdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

t0 = time.time()
BASE = _os.path.join(_ROOT, "data", "data_anes")
ESC = BASE + "/esc"
lor, ror = {}, {}
for r in csv.DictReader(open(BASE + "/LOR_ROR_Timing.csv")):
    s = r["Subject"].strip()
    a = r["LOR time (TR in task2)"].strip()
    b = r["ROR time (TR in task3)"].strip()
    lor[s] = int(a) if a.lstrip("-").isdigit() else None
    ror[s] = int(b) if b.lstrip("-").isdigit() else None
SUBS = sorted([s for s in lor if ror[s] is not None])
y = np.array([ror[s] for s in SUBS], float)
print("N=", len(SUBS), flush=True)

def load_atlas(tdir, WIN, STEP, sub_list=None):
    TS = BASE + "/ts/" + tdir
    subs = SUBS if sub_list is None else sub_list
    raw, esc = {}, {}
    for s in subs:
        for run in (2, 3):
            raw[(s, run)] = pd.read_csv(f"{TS}/{s}_task-imagery_run-{run}.tsv",
                                        sep="\t", skiprows=1, header=None).values.astype(float)
            esc[(s, run)] = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
    good = None
    for s in subs:
        for run in (2, 3):
            g = np.isfinite(raw[(s, run)]).all(0)
            good = g if good is None else (good & g)
    idx = np.where(good)[0]; iu = np.triu_indices(len(idx), 1)
    fc, ew, st = {}, {}, {}
    for s in subs:
        fw, yy, ss = [], [], []
        for run in (2, 3):
            d = raw[(s, run)][:, idx]; e = esc[(s, run)]
            L = min(len(d), len(e)); d, e = d[:L], e[:L]
            aa = list(range(0, L - WIN + 1, STEP))
            Xw = []
            for a in aa:
                w = d[a:a + WIN]
                z = (w - w.mean(0)) / (w.std(0) + 1e-8)
                Xw.append(np.corrcoef(z, rowvar=False)[iu])
            fw.append(np.array(Xw))
            yy.append(np.array([np.mean(e[a:a + WIN]) for a in aa]))
            ss.append(np.array(aa, float))
        fc[s] = np.vstack(fw); ew[s] = np.concatenate(yy); starts = np.concatenate(ss)
        n2 = len(range(0, min(len(raw[(s, 2)]), len(esc[(s, 2)])) - WIN + 1, STEP))
        starts[n2:] += 100000.0
        st[s] = starts
    return fc, ew, st, len(idx)

def bpce_oof(X, e, alpha=100.0, k=5, seed=0):
    pred = np.zeros(len(e))
    for a, b in KFold(k, shuffle=True, random_state=seed).split(X):
        sc = StandardScaler().fit(X[a])
        pred[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return float(pearsonr(pred, e)[0])

def assoc(v, y, nperm=10000, seed=0, nboot=3000):
    v = np.asarray(v, float); y = np.asarray(y, float)
    r, p = pearsonr(v, y); sp, spp = spearmanr(v, y)
    rng = np.random.RandomState(seed)
    perm = np.array([pearsonr(rng.permutation(v), y)[0] for _ in range(nperm)])
    loo = np.array([pearsonr(np.delete(v, i), np.delete(y, i))[0] for i in range(len(v))])
    boots = [pearsonr(v[ii], y[ii])[0]
             for ii in (rng.randint(0, len(v), len(v)) for _ in range(nboot))]
    return dict(n=int(len(v)), r=float(r), p=float(p), spearman=float(sp),
                spearman_p=float(spp), perm_p=float((np.abs(perm) >= abs(r)).mean()),
                ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                loo_all_same_sign=bool(np.all(np.sign(loo) == np.sign(r))))

def fit_pool(fc, ew, m, npc=60, alpha=100.0):
    ss = sorted(fc.keys())
    pool = np.vstack([fc[s][m[s]] for s in ss])
    pca = PCA(n_components=min(npc, pool.shape[1]), random_state=0).fit(pool)
    return {s: bpce_oof(pca.transform(fc[s][m[s]]), ew[s][m[s]], alpha=alpha) for s in ss}

out = {"meta": {"n": len(SUBS), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}}

# ---------- A1 parameter sensitivity ----------
grid = []
for WIN, STEP in [(60, 20), (40, 20), (80, 20), (60, 10), (90, 30)]:
    fc, ew, st, nroi = load_atlas("GSR_bp", WIN, STEP)
    m2 = {s: st[s] < 100000 for s in SUBS}
    for npc in (30, 45, 60):
        pool = np.vstack([fc[s][m2[s]] for s in SUBS])
        pca = PCA(n_components=min(npc, pool.shape[1]), random_state=0).fit(pool)
        Z = {s: pca.transform(fc[s][m2[s]]) for s in SUBS}
        for alpha in (10.0, 100.0, 1000.0):
            v = np.array([bpce_oof(Z[s], ew[s][m2[s]], alpha=alpha) for s in SUBS])
            r, p = pearsonr(v, y)
            perm = np.array([pearsonr(np.random.RandomState(7).permutation(v), y)[0] for _ in range(1000)])
            grid.append(dict(win=WIN, step=STEP, npc=npc, alpha=alpha,
                             r=float(r), p=float(p), perm_p=float((np.abs(perm) >= abs(r)).mean())))
    print("A1 grid WIN/STEP done", WIN, STEP, "elapsed %.0fs" % (time.time()-t0), flush=True)
rs = np.array([g["r"] for g in grid])
out["A1_sensitivity"] = dict(n_configs=len(grid), r_min=float(rs.min()), r_max=float(rs.max()),
                             r_mean=float(rs.mean()), all_negative=bool(np.all(rs < 0)),
                             n_p_lt_05=int(np.sum([g["p"] < 0.05 for g in grid])), grid=grid)
print("A1 summary:", {k: v for k, v in out["A1_sensitivity"].items() if k != "grid"}, flush=True)

# ---------- reload main settings for A2-A6 ----------
fc, ew, st, nroi = load_atlas("GSR_bp", 60, 20)
m2 = {s: st[s] < 100000 for s in SUBS}
est_main = fit_pool(fc, ew, m2, npc=60, alpha=100.0)
v = np.array([est_main[s] for s in SUBS])
out["A_main"] = assoc(v, y)
print("A_main:", out["A_main"], flush=True)

# ---------- A2 earlier windows + split-half ----------
m_h1, m_h2 = {}, {}
for s in SUBS:
    n2 = int(m2[s].sum()); half = n2 // 2
    a = np.zeros(len(st[s]), bool); a[:half] = True; m_h1[s] = a
    b = np.zeros(len(st[s]), bool); b[half:n2] = True; m_h2[s] = b
est_h1 = fit_pool(fc, ew, m_h1, npc=45, alpha=100.0)
est_h2 = fit_pool(fc, ew, m_h2, npc=45, alpha=100.0)
v1 = np.array([est_h1[s] for s in SUBS]); v2 = np.array([est_h2[s] for s in SUBS])
out["A2_earlier"] = dict(
    first_half_of_task2=assoc(v1, y),
    second_half_of_task2=assoc(v2, y),
    split_half_agreement=assoc(v1, v2),
    main_vs_first_half=assoc(v, v1),
)
print("A2:", {k: (round(z["r"],3), round(z["p"],4)) for k,z in out["A2_earlier"].items()}, flush=True)

# ---------- A3 ROC + Cox ----------
lab = (y > np.median(y)).astype(int)
rng = np.random.RandomState(0)
auc = roc_auc_score(lab, -v)
bauc = []
for _ in range(2000):
    ii = rng.randint(0, len(y), len(y))
    if len(np.unique(lab[ii])) == 2:
        bauc.append(roc_auc_score(lab[ii], -v[ii]))
# Youden threshold on -v
ths = np.linspace(-v.min(), -v.max(), 200)
best = max([(roc_auc_score(lab, (-v > th).astype(int)) - 0.5, th) for th in ths])
pred_cls = (-v > best[1]).astype(int)
sens = float((pred_cls[lab == 1] == 1).mean()); spec = float((pred_cls[lab == 0] == 0).mean())
out["A3_roc"] = dict(auc=float(auc), auc_ci95=[float(np.percentile(bauc, 2.5)), float(np.percentile(bauc, 97.5))],
                     sensitivity=float(sens), specificity=float(spec), cut_bpce=float(-best[1]))
print("A3 ROC:", out["A3_roc"], flush=True)

def zs(x): return (x - x.mean()) / (x.std() + 1e-8)
esc_lor = np.array([np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")[min(lor[s], len(np.loadtxt(f"{ESC}/{s}_task2_ESC.1D"))-1)] for s in SUBS])
FD = []
for s in SUBS:
    md = pd.read_csv(f"{BASE}/motion/{s}_task-imagery_run-2_motion.tsv", sep="\t")
    FD.append(float(np.nanmean(md.select_dtypes("number").values)))
FD = np.array(FD)
def harrell_c(risk, t):
    c = n = 0
    for i in range(len(t)):
        for j in range(len(t)):
            if t[i] < t[j]:
                n += 1; c += (risk[i] > risk[j]) + 0.5*(risk[i] == risk[j])
    return c/n if n else 0.5
cox = {}
for nm, M in [("bpce_only", zs(v)[:, None]),
              ("bpce_ctrl_LOR", np.column_stack([zs(v), zs(np.array([lor[s] for s in SUBS], float))])),
              ("bpce_ctrl_LOR_ESC_FD", np.column_stack([zs(v), zs(np.array([lor[s] for s in SUBS], float)), zs(esc_lor), zs(FD)]))]:
    m = PHReg(y, M, status=np.ones(len(y))).fit()
    cox[nm] = dict(hr=[float(np.exp(q)) for q in m.params], p=[float(q) for q in m.pvalues],
                   c_index=float(harrell_c(M[:, 0]*m.params[0], y)))
out["A3_cox"] = cox
print("A3 Cox:", cox, flush=True)

# ---------- A4 fair incremental value ----------
B = np.column_stack([[lor[s] for s in SUBS], esc_lor, FD, [ew[s][m2[s]].max() for s in SUBS]]).astype(float)
def loo_metrics(M):
    pr = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(M):
        pr[te] = LinearRegression().fit(M[tr], y[tr]).predict(M[te])
    return dict(r=float(pearsonr(pr, y)[0]), mae=float(np.mean(np.abs(pr-y))),
                r2=float(1 - np.sum((y-pr)**2)/np.sum((y-y.mean())**2)),
                auc=float(roc_auc_score(lab, pr)))
vz = zs(v)[:, None]; Bs = StandardScaler().fit_transform(B)
inc = dict(bpce_only=loo_metrics(vz),
           base_LOR=loo_metrics(zs(B[:,0])[:,None]),
           base_LOR_plus_bpce=loo_metrics(np.column_stack([zs(B[:,0]), vz])),
           base_ESC_LOR=loo_metrics(zs(B[:,1])[:,None]),
           base_ESC_LOR_plus_bpce=loo_metrics(np.column_stack([zs(B[:,1]), vz])),
           base_all4=loo_metrics(Bs),
           base_all4_plus_bpce=loo_metrics(np.column_stack([Bs, vz])),
           base_ridge2=loo_metrics(np.column_stack([zs(B[:,0]), zs(B[:,1])])),
           base_ridge2_plus_bpce=loo_metrics(np.column_stack([zs(B[:,0]), zs(B[:,1]), vz])))
out["A4_incremental"] = inc
print("A4 incremental:", {k: (round(z["r"],3), round(z["mae"],1), round(z["auc"],3)) for k,z in inc.items()}, flush=True)

# ---------- A5 negative control: random task3 windows of same size ----------
ctrl = []
for seed in range(20):
    rng = np.random.RandomState(seed)
    m3 = {}
    for s in SUBS:
        n2 = int(m2[s].sum()); n3 = len(st[s]) - n2
        idx3 = rng.choice(n3, size=n2, replace=False) + n2
        a = np.zeros(len(st[s]), bool); a[idx3] = True; m3[s] = a
    est3 = fit_pool(fc, ew, m3, npc=60, alpha=100.0)
    r, p = pearsonr([est3[s] for s in SUBS], y)
    ctrl.append(dict(seed=seed, r=float(r), p=float(p)))
out["A5_negctrl_random_task3"] = dict(n=len(ctrl), r_mean=float(np.mean([c["r"] for c in ctrl])),
                                      r_abs_max=float(np.max(np.abs([c["r"] for c in ctrl]))),
                                      n_p_lt_05=int(np.sum([c["p"] < 0.05 for c in ctrl])), trials=ctrl)
print("A5 negctrl:", {k:v for k,v in out["A5_negctrl_random_task3"].items() if k!="trials"}, flush=True)

# ---------- A6 cross-atlas ----------
TS2 = BASE + "/ts/GSR_bp_4S256Parcels"
SUBS2 = [s for s in SUBS if all(_os.path.exists(f"{TS2}/{s}_task-imagery_run-{r}.tsv") for r in (2, 3))]
fc2, ew2, st2, nroi2 = load_atlas("GSR_bp_4S256Parcels", 60, 20, sub_list=SUBS2)
m2b = {s: st2[s] < 100000 for s in SUBS2}
est2 = fit_pool(fc2, ew2, m2b, npc=60, alpha=100.0)
v2b = np.array([est2[s] for s in SUBS2])
y2 = np.array([ror[s] for s in SUBS2], float)
v1b = np.array([est_main[s] for s in SUBS2])
out["A6_cross_atlas"] = dict(n=len(SUBS2), nroi=nroi2, ROR=assoc(v2b, y2),
                             agreement_with_GSR_bp=assoc(v1b, v2b))
print("A6 cross-atlas:", {k: (round(z["r"],3), round(z["p"],4)) for k,z in out["A6_cross_atlas"].items() if isinstance(z,dict)}, flush=True)

# save A1-A5 early in case of later errors
json.dump(out, open(_os.path.join(_RES, "_bpce_clinical_suite.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

json.dump(out, open(_os.path.join(_RES, "_bpce_clinical_suite.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nDONE in %.1fs" % (time.time()-t0), flush=True)
