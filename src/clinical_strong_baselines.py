# -*- coding: utf-8 -*-
"""Exploratory clinical-endpoint comparison of strong OOF baselines.

Uses stored per-subject OOF correlation scores from _bpce_esc_strong_baselines.json
(random five-fold protocol) and ROR annotations; no model refitting required.
Strictly exploratory, no clinical utility claim.
"""
import os as _os, sys, json, csv, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_D = _CFG["data"]
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, _CFG["outputs"]["results_dir"])
import numpy as np, pandas as pd
from scipy.stats import pearsonr, t as tdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

BASE = _os.path.join(_ROOT, _D["discovery_esc"], "..")
ESC = _os.path.join(_ROOT, _D["discovery_esc"])
SB = json.load(open(_os.path.join(_RES, "_bpce_esc_strong_baselines.json"), encoding="utf-8"))
G = SB["GSR156_20"]
SUBS = G["subs"]
METHODS = list(G["est"][SUBS[0]].keys())
lor, ror = {}, {}
for r in csv.DictReader(open(_os.path.join(_ROOT, _D["discovery_timing_csv"]), encoding="utf-8-sig")):
    s = r["Subject"].strip()
    a = r["LOR time (TR in task2)"].strip()
    b = r["ROR time (TR in task3)"].strip()
    lor[s] = int(a) if a.lstrip("-").isdigit() else None
    ror[s] = int(b) if b.lstrip("-").isdigit() else None
y = np.array([ror[s] for s in SUBS], float)
N = len(SUBS)
med = float(np.median(y))
lab = (y > med).astype(int)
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

esc_lor = np.array([np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")[min(lor[s], len(np.loadtxt(f"{ESC}/{s}_task2_ESC.1D")) - 1)]
                    for s in SUBS])
FD = []
for s in SUBS:
    md = pd.read_csv(_os.path.join(BASE, "motion", f"{s}_task-imagery_run-2_motion.tsv"), sep="\t")
    FD.append(float(np.nanmean(md.select_dtypes("number").values)))
FD = np.array(FD)
LOR = np.array([lor[s] for s in SUBS], float)
X0 = StandardScaler().fit_transform(np.column_stack([LOR, esc_lor, FD]))
p0 = LogisticRegression(max_iter=2000).fit(X0, lab).predict_proba(X0)[:, 1]
thr = np.linspace(0.10, 0.90, 41)
def nb(pred, t):
    pos = (pred >= t).astype(int)
    return (np.sum(pos * lab) - np.sum(pos * (1 - lab)) * t / (1 - t)) / N
nb0 = np.array([nb(p0, v) for v in thr])
nb_all = np.array([nb(np.ones(N), v) for v in thr])

out = dict(meta=dict(n=N, protocol="random five-fold OOF (strong-baseline comparison protocol)",
                     source="results/_bpce_esc_strong_baselines.json",
                     endpoint="ROR median split (1348 TR) and Cox time-to-ROR",
                     note="exploratory; direction-aligned 'later-emergence' score for AUC/Cox"))
out["models"] = {}
for m in METHODS:
    v = np.array([G["est"][s][m] for s in SUBS], float)
    r, p = pearsonr(v, y)
    sign = -1.0 if r < 0 else 1.0   # later-emergence direction
    vl = sign * v
    perm = np.array([roc_auc_score(lab, RNG.permutation(vl)) for _ in range(2000)])
    auc = float(roc_auc_score(lab, vl))
    X1 = np.column_stack([X0, zs(vl)])
    p1 = LogisticRegression(max_iter=2000).fit(X1, lab).predict_proba(X1)[:, 1]
    nb1 = np.array([nb(p1, t) for t in thr])
    m_cox = PHReg(y, zs(vl)[:, None], status=np.ones(N)).fit()
    out["models"][m] = dict(
        r_ror=float(r), p_ror=float(p), auc_late=float(auc),
        auc_perm_p=float((np.sum(perm >= auc) + 1) / 2001),
        cox_hr_late=float(np.exp(m_cox.params[0])), cox_p=float(m_cox.pvalues[0]),
        c_index_late=float(harrell_c(zs(vl) * m_cox.params[0], y)),
        dca_auc=float(roc_auc_score(lab, p1)),
        dca_wins=int(np.sum((nb1 > nb0) & (nb1 > nb_all))))
    print(f"{m:18s} r={r:+.3f} AUC={auc:.3f} perm_p={out['models'][m]['auc_perm_p']:.4f} "
          f"CoxHR={out['models'][m]['cox_hr_late']:.2f} p={out['models'][m]['cox_p']:.4f} "
          f"C={out['models'][m]['c_index_late']:.3f} DCA={out['models'][m]['dca_wins']}/41", flush=True)
out["clinical_baseline"] = dict(auc=float(roc_auc_score(lab, p0)))
p_out = _os.path.join(_RES, "_bpce_clinical_strong_baselines.json")
json.dump(out, open(p_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("WROTE", p_out)
