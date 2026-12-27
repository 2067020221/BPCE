# -*- coding: utf-8 -*-
"""Exploratory clinical-value analysis on primary-protocol (blocked + gap) BPCE scores.

Uses per-subject BPCE_P scores from _bpce_incremental_controls.json and clinical
annotations from the source dataset. Strictly exploratory: no clinical utility claim.
"""
import os as _os, sys, json, csv, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_D = _CFG["data"]
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, _CFG["outputs"]["results_dir"])
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

t0 = time.time()
BASE = _os.path.join(_ROOT, _D["discovery_esc"], "..")
ESC = _os.path.join(_ROOT, _D["discovery_esc"])
INC = json.load(open(_os.path.join(_RES, "_bpce_incremental_controls.json"), encoding="utf-8"))
BLOCK = INC["results"]["blocked_with_gap"]

lor, ror = {}, {}
for r in csv.DictReader(open(_os.path.join(_ROOT, _D["discovery_timing_csv"]), encoding="utf-8-sig")):
    s = r["Subject"].strip()
    a = r["LOR time (TR in task2)"].strip()
    b = r["ROR time (TR in task3)"].strip()
    lor[s] = int(a) if a.lstrip("-").isdigit() else None
    ror[s] = int(b) if b.lstrip("-").isdigit() else None
SUBS = sorted([s for s in BLOCK["FC_only"]["est"] if ror.get(s) is not None])
y = np.array([ror[s] for s in SUBS], float)
N = len(SUBS)
RNG = np.random.RandomState(0)

def zs(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-8)

def harrell_c(risk, t):
    c = n = 0
    for i in range(len(t)):
        for j in range(len(t)):
            if t[i] < t[j]:
                n += 1
                c += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return c / n if n else 0.5

def auc_stats(score, lab, n_perm=2000, n_boot=1000):
    """lab=1 denotes later emergence; -score is the 'later' risk score."""
    s = -np.asarray(score, float)
    auc = float(roc_auc_score(lab, s))
    perm = np.array([roc_auc_score(lab, RNG.permutation(s)) for _ in range(n_perm)])
    p_perm = float((np.sum(perm >= auc) + 1) / (n_perm + 1))
    idx = RNG.randint(0, N, size=(n_boot, N))
    bauc = np.array([roc_auc_score(lab[idx[b]], s[idx[b]])
                     if len(np.unique(lab[idx[b]])) > 1 else np.nan for b in range(n_boot)])
    bauc = bauc[np.isfinite(bauc)]
    ths = np.linspace(s.min(), s.max(), 200)
    best = max([(roc_auc_score(lab, (s > th).astype(int)) - 0.5, th) for th in ths])
    pred = (s > best[1]).astype(int)
    sens = float((pred[lab == 1] == 1).mean())
    spec = float((pred[lab == 0] == 0).mean())
    return dict(auc=auc, perm_p=p_perm,
                ci95=[float(np.percentile(bauc, 2.5)), float(np.percentile(bauc, 97.5))],
                sensitivity=sens, specificity=spec, cut_late_score=float(-best[1]))

out = {"meta": dict(n=N, window_set="task2+3", protocol="blocked_zero_overlap_60TR_gap",
                    source="results/_bpce_incremental_controls.json",
                    note="strictly exploratory; no clinical utility claim")}
med = float(np.median(y))
q75 = float(np.percentile(y, 75))
out["meta"]["median_ROR_TR"] = med
out["meta"]["q75_ROR_TR"] = q75
out["thresholds"] = {}
score_keys = ["FC_only", "time_linear", "time_spline", "pk_history",
              "FC+time_linear", "FC+time_spline", "FC+pk_history", "FC+time_spline+pk_history"]
avail = [k for k in score_keys if k in BLOCK and all(s in BLOCK[k]["est"] for s in SUBS)]
for tname, cut in [("median", med), ("q75", q75)]:
    lab = (y > cut).astype(int)  # 1 = later emergence; -BPCE is the 'later' score
    out["thresholds"][tname] = {k: auc_stats(np.array([BLOCK[k]["est"][s] for s in SUBS]), lab)
                                for k in avail}

# Cox PH and incremental prediction with baseline covariates
esc_lor = np.array([np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")[min(lor[s], len(np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")) - 1)]
                    for s in SUBS])
FD = []
for s in SUBS:
    md = pd.read_csv(_os.path.join(BASE, "motion", f"{s}_task-imagery_run-2_motion.tsv"), sep="\t")
    FD.append(float(np.nanmean(md.select_dtypes("number").values)))
FD = np.array(FD)
LOR = np.array([lor[s] for s in SUBS], float)
# four baseline covariates: LOR, ESC@LOR, FD, max window-mean ESC in task2
ew_max = np.zeros(N)
for i, s in enumerate(SUBS):
    e = np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")
    win, step = _CFG["windows"]["length_TR"], _CFG["windows"]["step_TR"]
    aa = list(range(0, len(e) - win + 1, step))
    ew_max[i] = max(np.mean(e[a:a + win]) for a in aa)
BASE4 = np.column_stack([LOR, esc_lor, FD, ew_max]).astype(float)

def cox1(name, x, extra=None):
    M = zs(x)[:, None] if extra is None else np.column_stack([zs(x), zs(extra)])
    m = PHReg(y, M, status=np.ones(N)).fit()
    return dict(hr=[float(np.exp(q)) for q in m.params], p=[float(q) for q in m.pvalues],
                c_index=float(harrell_c(M[:, 0] * m.params[0], y)))

def cox_multi(name, M):
    m = PHReg(y, StandardScaler().fit_transform(M), status=np.ones(N)).fit()
    return dict(hr=[float(np.exp(q)) for q in m.params], p=[float(q) for q in m.pvalues])

b = np.array([BLOCK["FC_only"]["est"][s] for s in SUBS])
tl = np.array([BLOCK["time_linear"]["est"][s] for s in SUBS])
pk = np.array([BLOCK["pk_history"]["est"][s] for s in SUBS])
out["cox"] = {
    "bpce_only": cox1("bpce", b),
    "bpce_ctrl_LOR": cox1("bpce", b, LOR),
    "bpce_ctrl_LOR_ESC_FD": cox_multi("multi", np.column_stack([b, LOR, esc_lor, FD])),
    "time_linear_only": cox1("time", tl),
    "pk_history_only": cox1("pk", pk),
    "FC_plus_pk_only": cox1("fc_pk", np.array([BLOCK["FC+pk_history"]["est"][s] for s in SUBS])),
}

def loo_metrics(M):
    pr = np.zeros(N)
    M = np.asarray(M, float)
    for tr, te in LeaveOneOut().split(M):
        pr[te] = LinearRegression().fit(M[tr], y[tr]).predict(M[te])
    lab = (y > med).astype(int)
    return dict(r=float(pearsonr(pr, y)[0]),
                mae=float(np.mean(np.abs(pr - y))),
                r2=float(1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2)),
                auc=float(roc_auc_score(lab, pr)))

Bz = StandardScaler().fit_transform(BASE4)
bz = zs(b)[:, None]
out["incremental_loo"] = {
    "bpce_only": loo_metrics(bz),
    "base_LOR": loo_metrics(zs(LOR)[:, None]),
    "base_LOR_plus_bpce": loo_metrics(np.column_stack([zs(LOR), b])),
    "base_all4": loo_metrics(Bz),
    "base_all4_plus_bpce": loo_metrics(np.column_stack([Bz, b])),
    "base_all4_plus_time_linear": loo_metrics(np.column_stack([Bz, tl])),
}

# Decision curve analysis: baseline logistic (LOR, ESC@LOR, FD) vs +BPCE
lab = (y > med).astype(int)
X0 = StandardScaler().fit_transform(np.column_stack([LOR, esc_lor, FD]))
X1 = np.column_stack([X0, zs(b)])
p0 = LogisticRegression(max_iter=2000).fit(X0, lab).predict_proba(X0)[:, 1]
p1 = LogisticRegression(max_iter=2000).fit(X1, lab).predict_proba(X1)[:, 1]
thr = np.linspace(0.10, 0.90, 41)
def nb(pred, t):
    pos = (pred >= t).astype(int)
    tp = np.sum(pos * lab)
    fp = np.sum(pos * (1 - lab))
    return (tp / N) - (fp / N) * (t / (1 - t))
out["decision_curve"] = dict(
    auc_base=float(roc_auc_score(lab, p0)), auc_base_plus_bpce=float(roc_auc_score(lab, p1)),
    thresholds=[float(v) for v in thr],
    nb_baseline=[float(nb(p0, v)) for v in thr],
    nb_baseline_plus_bpce=[float(nb(p1, v)) for v in thr],
    nb_treat_all=[float(nb(np.ones(N), v)) for v in thr],
    n_points_bpce_beats_baseline_and_all=int(sum(
        (nb(p1, v) > nb(p0, v)) and (nb(p1, v) > nb(np.ones(N), v)) for v in thr)))
out["runtime_s"] = round(time.time() - t0, 2)
p_out = _os.path.join(_RES, "_bpce_clinical_exploratory_primary.json")
json.dump(out, open(p_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("WROTE", p_out)
print("AUC median:", out["thresholds"]["median"]["FC_only"])
print("AUC median time_linear:", out["thresholds"]["median"]["time_linear"])
print("AUC median pk_history:", out["thresholds"]["median"]["pk_history"])
print("Cox:", out["cox"])
print("DCA:", {k: v for k, v in out["decision_curve"].items() if not isinstance(v, list)})
