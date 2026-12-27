# -*- coding: utf-8 -*-
"""Rebuild Dataset2_ESC_beh.npz from the Jang et al. (2024) supplementary .xlsb.

The external-validation scripts require a subject-aligned ESC/response cache
derived from '41467_2024_53299_MOESM4_ESM.xlsb', sheet 'Supplementary Fig 3'.
This script makes that derivation explicit and reproducible; the cache itself
is not redistributed with the code.
"""
import os as _os
import sys
import numpy as np
from pyxlsb import open_workbook

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import load_config

_CFG = load_config()
_D = _CFG["data"]
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
XLSB = _os.path.join(_ROOT, _D["external_supp_xlsb"])
OUT = _os.path.join(_ROOT, _D["external_esc_cache"])
SHEET = "Supplementary Fig 3"
ESC_COLS, BEH_COLS, T_COL, START_ROW = (83, 109), (109, 135), 1, 5


def main():
    if not _os.path.exists(XLSB):
        raise FileNotFoundError("Place the Jang et al. (2024) supplementary .xlsb at: " + XLSB)
    with open_workbook(XLSB) as wb:
        with wb.get_sheet(SHEET) as sh:
            rows = list(sh.rows())

    def cv(i, j):
        return rows[i][j].v if i < len(rows) and j < len(rows[i]) else None

    subs = [str(cv(2, j)) for j in range(*ESC_COLS)]
    beh_subs = [str(cv(2, j)) for j in range(*BEH_COLS)]
    assert subs == beh_subs, "ESC and behavioral column headers do not match"

    t, esc, resp = [], [], []
    for i in range(START_ROW, len(rows)):
        tv = cv(i, T_COL)
        if tv is None:
            continue
        try:
            tv = float(tv)
        except (TypeError, ValueError):
            continue
        e = [float(cv(i, j)) if cv(i, j) is not None else np.nan for j in range(*ESC_COLS)]
        r = [float(cv(i, j)) if cv(i, j) is not None else np.nan for j in range(*BEH_COLS)]
        t.append(tv)
        esc.append(e)
        resp.append(r)
    t = np.asarray(t, float)
    esc = np.asarray(esc, float)
    resp = np.asarray(resp, float)
    assert esc.shape[1] == len(subs) == 26
    _os.makedirs(_os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, subjects=np.asarray(subs), t=t, esc=esc, resp=resp)
    print("WROTE", OUT, "subjects", len(subs), "timepoints", len(t))


if __name__ == "__main__":
    main()
