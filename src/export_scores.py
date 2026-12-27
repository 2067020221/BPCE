# -*- coding: utf-8 -*-
"""Export subject-level score table for supplementary material (M7)."""
import os as _os, csv, json
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
ROOT = _os.path.dirname(_os.path.dirname(os.path.abspath(__file__)))
RES = _os.path.join(ROOT, _CFG["outputs"]["results_dir"])
OUT = _os.path.join(ROOT, "supplementary", "per_subject_scores.csv")
os_makedirs = _os.makedirs

def load(name):
    return json.load(open(_os.path.join(RES, name), encoding="utf-8"))

inc = load("_bpce_incremental_controls.json")
err = load("_bpce_oof_error_metrics.json")
sb = load("_bpce_strict_strong_baselines.json")
v11 = load("_bpce_v11_audits.json")

bg = inc["results"]["blocked_with_gap"]
subs = sorted(bg["FC_only"]["est"].keys())
lor = {}
for r in csv.DictReader(open(_os.path.join(ROOT, _CFG["data"]["discovery_timing_csv"]), encoding="utf-8-sig")):
    ro = r["ROR time (TR in task3)"].strip()
    lor[r["Subject"].strip()] = int(ro) if ro.lstrip("-").isdigit() else None

rows = []
for s in subs:
    row = {"subject": s, "ROR_TR": lor.get(s)}
    row["BPCE_primary_sharedPCA_rESC"] = bg["FC_only"]["est"][s]
    row["BPCE_primary_looPCA_rESC"] = v11["loo_pca"]["loo_pca_scores"][s]
    for mk, m in [("time_linear", "linear_time_only"), ("time_spline", "time_spline_only"),
                  ("pk_history", "strict_PK_only"), ("FC+time_linear", "FC+linear_time"),
                  ("FC+time_spline", "FC+time_spline"), ("FC+pk_history", "FC+strict_PK"),
                  ("FC+time_spline+pk_history", "FC+spline+strict_PK")]:
        row["rESC_" + m] = bg[mk]["est"][s]
    for m in ["FC_only", "FC+pk_history", "time_linear", "strict_PK_history"]:
        pass
    for m in ["FC_only", "FC+pk_history", "time_linear", "time_spline", "pk_history"]:
        if s in err["per_subject"].get(m, {}):
            for k in ("mse", "r2", "r"):
                row[m + "_" + k] = err["per_subject"][m][s][k]
    for m in ["BPCE", "BPCE_tuned", "PLS_OOF", "rCCA_OOF", "KRR_OOF", "Lag1_OOF", "Lag3_OOF"]:
        row["strictbase_" + m + "_rESC"] = sb["per_subject"][m][s]["r"]
        row["strictbase_" + m + "_mse"] = sb["per_subject"][m][s]["mse"]
    row["fc_pk_diag_delta_mse"] = v11["fc_pk_diag"]["per_subject"][s]["delta_mse"]
    row["fc_pk_diag_r_pk"] = v11["fc_pk_diag"]["per_subject"][s]["r_pk"]
    row["fc_pk_diag_r_fcpk"] = v11["fc_pk_diag"]["per_subject"][s]["r_fcpk"]
    rows.append(row)

os_makedirs(_os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("WROTE", OUT, "rows", len(rows), "cols", len(rows[0]))
