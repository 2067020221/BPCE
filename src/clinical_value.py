# -*- coding: utf-8 -*-
"""Clinical-value experiment: can a strictly pre-ROR BPCE predict the later ROR?

Leakage control (strict prospective):
  - ROR time is a TR index inside task3.
  - For each subject, only windows whose END (a+60) <= ROR_tr are kept,
    plus all task2 windows (task2 precedes task3 entirely).
  - PCA and Ridge are refit ONLY on this pre-ROR window pool; no window after
    any subject's ROR enters the feature space or model fitting.
  - Baselines for incremental value are also restricted to pre-ROR quantities.
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
sys.path.insert(0, _os.path.join(_ROOT, "src"))
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.metrics import roc_auc_score
import bpce_toolbox as tb
from config import load_config

t0 = time.time()
_W = load_config()["windows"]
BASE = _os.path.join(_ROOT, "data", "data_anes")
ESC = BASE + "/esc"
TS = BASE + "/ts/GSR_bp"
WIN, STEP = _W["length_TR"], _W["step_TR"]

lor, ror = {}, {}
for r in csv.DictReader(open(BASE + "/LOR_ROR_Timing.csv")):
    s = r["Subject"].strip()
    a = r["LOR time (TR in task2)"].strip()
    b = r["ROR time (TR in task3)"].strip()
    lor[s] = int(a) if a.lstrip("-").isdigit() else None
    ror[s] = int(b) if b.lstrip("-").isdigit() else None

SUBS = sorted([s for s in lor if s in ror and
               all(_os.path.exists(f"{TS}/{s}_task-imagery_run-{k}.tsv") and
                   _os.path.exists(f"{ESC}/{s}_task{k}_ESC.1D") for k in (2, 3))])
SUBS20 = [s for s in SUBS if ror[s] is not None]
print("N=", len(SUBS), " ROR subset=", len(SUBS20), flush=True)

raw, esc = {}, {}
for s in SUBS:
    for run in (2, 3):
        raw[(s, run)] = pd.read_csv(f"{TS}/{s}_task-imagery_run-{run}.tsv",
                                    sep="\t", skiprows=1, header=None).values.astype(float)
        esc[(s, run)] = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
good26 = None
for s in SUBS:
    for run in (2, 3):
        g = np.isfinite(raw[(s, run)]).all(0)
        good26 = g if good26 is None else (good26 & g)
idx = np.where(good26)[0]
iu = np.triu_indices(len(idx), 1)
print("finite ROI cols=", len(idx), flush=True)

# build per-window FC + window-start TR + window-mean ESC, separately for task2 / task3
fc, ew, starts, FD = {}, {}, {}, {}
for s in SUBS:
    fw, yy, ss = [], [], []
    for run in (2, 3):
        d = raw[(s, run)][:, idx]; e = esc[(s, run)]
        L = min(len(d), len(e)); d, e = d[:L], e[:L]
        Xw = []
        aa = list(range(0, L - WIN + 1, STEP))
        for a in aa:
            w = d[a:a + WIN]
            z = (w - w.mean(0)) / (w.std(0) + 1e-8)
            Xw.append(np.corrcoef(z, rowvar=False)[iu])
        fw.append(np.array(Xw))
        yy.append(np.array([np.mean(e[a:a + WIN]) for a in aa]))
        ss.append(np.array(aa, float))
    fc[s] = np.vstack(fw); ew[s] = np.concatenate(yy); starts[s] = np.concatenate(ss)
    n2 = len(range(0, min(len(raw[(s, 2)]), len(esc[(s, 2)])) - WIN + 1, STEP))
    starts[s][n2:] += 100000.0   # mark task3 windows so task2 is always strictly earlier
    try:
        md = pd.read_csv(f"{BASE}/motion/{s}_task-imagery_run-2_motion.tsv", sep="\t")
        FD[s] = float(np.nanmean(md.select_dtypes("number").values))
    except Exception:
        FD[s] = np.nan

# prospective masks
def mask_pre(s):
    """all task2 windows + task3 windows ending strictly before ROR_tr"""
    st = starts[s]; n2 = int((st < 100000).sum())
    keep = np.zeros(len(st), bool)
    keep[:n2] = True
    if ror[s] is None:
        keep[n2:] = True
    else:
        keep[n2:] = (st[n2:] - 100000.0 + WIN <= float(ror[s]))
    return keep

def mask_t2(s):
    return starts[s] < 100000

MASKS = {
    "pre_ror": mask_pre,
    "task2_only": mask_t2,
}

def bpce_oof(X, e, k=5, alpha=100.0, seed=0):
    pred = np.zeros(len(e))
    for a, b in KFold(k, shuffle=True, random_state=seed).split(X):
        sc = StandardScaler().fit(X[a])
        pred[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return float(pearsonr(pred, e)[0])

def shift_null(X, e, shifts=(20, 40, 60, 120), k=5, alpha=100.0, seed=0):
    out = {}
    for sh in shifts:
        if sh < len(e):
            out[sh] = bpce_oof(X, np.roll(e, sh), k, alpha, seed)
    return out

def assoc(v, y, nperm=10000, seed=0, nboot=3000):
    v = np.asarray(v, float); y = np.asarray(y, float)
    ok = np.isfinite(v) & np.isfinite(y)
    v, y = v[ok], y[ok]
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

# full-window reference (strictly same ROI space, PCA on all 26)
Xall_full = np.vstack([fc[s] for s in SUBS])
pca_full = PCA(n_components=60, random_state=0).fit(Xall_full)
Zfull = {s: pca_full.transform(fc[s]) for s in SUBS}
BPCE_full = {s: bpce_oof(Zfull[s], ew[s]) for s in SUBS}

# pre-ROR baselines (no future info)
esc_lor = {s: float(esc[(s, 2)][min(lor[s], len(esc[(s, 2)])-1)]) for s in SUBS}
pre_max_esc = {s: float(ew[s][mask_pre(s)].max()) for s in SUBS}

out = {"meta": {"n_sub": len(SUBS), "n_ror": len(SUBS20), "win": WIN, "step": STEP,
                "roi": len(idx), "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
       "full": {}, "prospective": {}}

y = np.array([ror[s] for s in SUBS20], float)
out["full"]["ROR"] = assoc([BPCE_full[s] for s in SUBS20], y)
print("FULL  BPCE-ROR:", out["full"]["ROR"], flush=True)

for tag, mfun in MASKS.items():
    m = {s: mfun(s) for s in SUBS}
    counts = {s: int(m[s].sum()) for s in SUBS20}
    print("\n=== PROSPECTIVE", tag, "windows:", counts, flush=True)
    # PCA fitted ONLY on the pre-ROR windows of the 20 ROR-labelled subjects
    pool = np.vstack([fc[s][m[s]] for s in SUBS20])
    pca = PCA(n_components=min(60, pool.shape[1]), random_state=0).fit(pool)
    Z = {s: pca.transform(fc[s][m[s]]) for s in SUBS20}
    est, shift = {}, {}
    for s in SUBS20:
        Xs, es = Z[s], ew[s][m[s]]
        est[s] = bpce_oof(Xs, es)
        shift[s] = shift_null(Xs, es)
    out["prospective"][tag] = dict(
        n_win=counts,
        est=est,
        ROR=assoc([est[s] for s in SUBS20], y),
        corr_with_full=assoc([est[s] for s in SUBS20], [BPCE_full[s] for s in SUBS20]),
        shift_null=shift,
    )
    print("  BPCE_pre-ROR:", out["prospective"][tag]["ROR"], flush=True)
    print("  corr with full:", out["prospective"][tag]["corr_with_full"], flush=True)
    print("  shift null:", shift, flush=True)

    # ---- incremental clinical value over pre-ROR baselines ----
    base_names = ["LOR_time", "ESC_at_LOR", "FD_task2", "pre_max_ESC"]
    B = np.column_stack([[lor[s] for s in SUBS20],
                         [esc_lor[s] for s in SUBS20],
                         [FD[s] for s in SUBS20],
                         [pre_max_esc[s] for s in SUBS20]]).astype(float)
    B = np.nan_to_num(B, nan=np.nanmedian(B, 0))
    Bs = StandardScaler().fit_transform(B)
    v = np.array([est[s] for s in SUBS20], float).reshape(-1, 1)
    vs = StandardScaler().fit_transform(v)

    def cv_pred(M, target):
        pr = np.zeros(len(target))
        for tr, te in LeaveOneOut().split(M):
            pr[te] = LinearRegression().fit(M[tr], target[tr]).predict(M[te])
        return pr

    def metrics(M):
        pr = cv_pred(M, y)
        r = pearsonr(pr, y)[0]
        mae = float(np.mean(np.abs(pr - y)))
        ss_res = float(np.sum((y - pr) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot
        # median-split "delayed emergence" AUC (sensitivity analysis)
        lab = (y > np.median(y)).astype(int)
        auc = float(roc_auc_score(lab, pr))
        return dict(loo_r=float(r), loo_mae=mae, loo_r2=r2, auc_median_split=auc)

    m_base = metrics(Bs)
    m_plus = metrics(np.column_stack([Bs, vs]))
    m_only = metrics(vs)
    out["prospective"][tag]["incremental"] = dict(
        baselines=base_names, base=m_base, bpce_only=m_only, base_plus_bpce=m_plus,
        delta_loo_r2=float(m_plus["loo_r2"] - m_base["loo_r2"]),
        delta_auc=float(m_plus["auc_median_split"] - m_base["auc_median_split"]),
    )
    print("  incremental:", out["prospective"][tag]["incremental"], flush=True)

json.dump(out, open(_os.path.join(_RES, "_bpce_clinical_value.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nDONE in %.1fs" % (time.time() - t0), flush=True)
