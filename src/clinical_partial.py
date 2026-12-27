# -*- coding: utf-8 -*-
"""Partial correlation & collinearity check for prospective BPCE_task2."""
import os, json, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
d = json.load(open(os.path.join(R, "_bpce_clinical_value.json"), encoding="utf-8"))
est = d["prospective"]["task2_only"]["est"]
BASE = os.path.join(ROOT, "data", "data_anes")
lor = {}
for r in csv.DictReader(open(BASE + "/LOR_ROR_Timing.csv")):
    s = r["Subject"].strip()
    b = r["ROR time (TR in task3)"].strip()
    lor[s] = (int(r["LOR time (TR in task2)"].strip()),
              int(b) if b.lstrip("-").isdigit() else None)
subs = sorted(est)
y = np.array([lor[s][1] for s in subs], float)
v = np.array([est[s] for s in subs], float)
L = np.array([lor[s][0] for s in subs], float)
esc_lor = np.array([np.loadtxt(f"{BASE}/esc/{s}_task2_ESC.1D")[min(lor[s][0], len(np.loadtxt(f"{BASE}/esc/{s}_task2_ESC.1D"))-1)] for s in subs], float)
FD = []
for s in subs:
    try:
        md = pd.read_csv(f"{BASE}/motion/{s}_task-imagery_run-2_motion.tsv", sep="\t")
        FD.append(float(np.nanmean(md.select_dtypes("number").values)))
    except Exception:
        FD.append(np.nan)
FD = np.nan_to_num(np.array(FD), nan=np.nanmedian(FD))

def partial(x, y, C):
    C = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in C])
    rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    ry = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    r = pearsonr(rx, ry)[0]
    df = len(y) - C.shape[1]
    t = r * np.sqrt(df / max(1e-12, 1 - r*r))
    p = 2 * tdist.sf(abs(t), df)
    return dict(r=float(r), p=float(p), df=int(df))

out = {
    "corr_BPCE_task2_LOR_time": {"r": float(pearsonr(v, L)[0]), "p": float(pearsonr(v, L)[1])},
    "corr_LOR_time_ROR": {"r": float(pearsonr(L, y)[0]), "p": float(pearsonr(L, y)[1])},
    "partial_BPCE_ROR_ctrl_LOR": partial(v, y, [L]),
    "partial_BPCE_ROR_ctrl_LOR_ESC_FD": partial(v, y, [L, esc_lor, FD]),
    "corr_BPCE_task2_ESC_at_LOR": {"r": float(pearsonr(v, esc_lor)[0]), "p": float(pearsonr(v, esc_lor)[1])},
}
for k, val in out.items():
    print(k, val)
d["prospective"]["task2_only"]["partial_and_collinearity"] = out
json.dump(d, open(os.path.join(R, "_bpce_clinical_value.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
