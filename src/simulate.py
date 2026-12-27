# -*- coding: utf-8 -*-
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
_FIG = _os.path.join(_ROOT, "figs")
"""模拟研究 v2: 验证 BPCE 的统计性质 (方法类论文核心证据).

去掉有缺陷的低通分解(平滑后有效样本太少, 任何CV都不可靠), 聚焦三条
干净、可复现的方法学命题:

  P1 一致性/单调性: 耦合真值 0 -> 0.3 -> 0.6, BPCE 单调上升; 真值0时≈0
  P2 去偏性(核心): in-sample朴素相关随维度 D 膨胀到1.0(假阳性), BPCE(CV) 保持≈0
  P3 CV必要性: 高维 D>>T 时 naive=1.0 而 BPCE 仍能反映真实耦合差异
  P4 噪声稳健: SNR 从高到低, BPCE 按预期衰减但不产生假阳性
  P5 非线性稳健: 脑->药代为非线性(Hill/tanh)时, 线性Ridge近似仍检出耦合
  P6 循环移位对照: 真耦合时 lag0 应高于移位均值 (时间锁定信息)
"""
import numpy as np, json, time
from scipy.stats import pearsonr
import bpce_toolbox as tb
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_SIM = _CFG["simulation"]
WIN, STEP, NPC, ALPHA, K, SEED = (_W["length_TR"], _W["step_TR"], _W["pca_components"],
                                  _W["ridge_alpha"], _W["folds"], _W["fold_seed"])


t0 = time.time()
RNG = np.random.RandomState(_SIM["seed"])


def naive_corr(X, e):
    X = np.asarray(X, float)
    Xc = X - X.mean(0); ec = e - e.mean()
    b = np.linalg.lstsq(Xc, ec, rcond=None)[0]
    return float(pearsonr(Xc @ b, e)[0])


def pca1_corr(X, e):
    X = np.asarray(X, float); Xc = X - X.mean(0)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    return float(abs(pearsonr(Xc @ vt[0], e)[0]))


def meanabs_corr(X, e):
    return float(pearsonr(np.mean(np.abs(X), 1), e)[0])


METHODS = ["naive", "pca1", "meanabs", "BPCE"]


def measure(X, e):
    return {
        "naive": naive_corr(X, e),
        "pca1": pca1_corr(X, e),
        "meanabs": meanabs_corr(X, e),
        "BPCE": tb.bpce(X, e, k=K, alpha=ALPHA, seed=SEED),
    }


res = {}

# ---- P1: 单调性/一致性 ----
print("=== P1 consistency (coupling sweep) ===", flush=True)
p1 = []
for coupling in _SIM["coupling_grid"]:
    vals = {m: [] for m in METHODS}
    for rep in range(_SIM["repeats_P1"]):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=_SIM["D"][1], coupling=coupling,
                                   phasic_frac=_SIM["phasic_frac"], snr=1.0,
                                   seed=RNG.randint(1e8), drift=0.0)
        o = measure(X, e)
        for m in METHODS: vals[m].append(o[m])
    row = dict(coupling=coupling, **{m: float(np.mean(vals[m])) for m in METHODS},
               BPCE_sd=float(np.std(vals["BPCE"])))
    p1.append(row)
    print(f"  c={coupling:.2f} BPCE={row['BPCE']:+.3f}±{row['BPCE_sd']:.3f} "
          f"naive={row['naive']:+.3f} pca1={row['pca1']:+.3f}", flush=True)
res["P1"] = p1
res["P1_monotonic_r"] = float(pearsonr([r["coupling"] for r in p1],
                                       [r["BPCE"] for r in p1])[0])

# ---- P2: 去偏性 (核心) ----
print("=== P2 debiasing (dimension sweep, coupling=0) ===", flush=True)
p2 = []
for D in _SIM["D"]:
    vals = {m: [] for m in METHODS}
    for rep in range(_SIM["repeats_P2_P6"]):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=D, coupling=0.0,
                                   phasic_frac=_SIM["phasic_frac"], snr=1.0,
                                   seed=RNG.randint(1e8), drift=0.0)
        o = measure(X, e)
        for m in METHODS: vals[m].append(o[m])
    row = dict(D=D, T=200, **{m: float(np.mean(vals[m])) for m in METHODS})
    p2.append(row)
    print(f"  D={D:3d}/T=200 c=0 | naive={row['naive']:+.3f} "
          f"pca1={row['pca1']:+.3f} BPCE={row['BPCE']:+.3f}", flush=True)
res["P2"] = p2
res["false_positive_slope"] = {
    "naive_vs_D": float(np.polyfit([r["D"] for r in p2], [r["naive"] for r in p2], 1)[0]),
    "BPCE_vs_D": float(np.polyfit([r["D"] for r in p2], [r["BPCE"] for r in p2], 1)[0]),
}
print(f"  FP slope vs D: naive={res['false_positive_slope']['naive_vs_D']:+.4f} "
      f"BPCE={res['false_positive_slope']['BPCE_vs_D']:+.4f}", flush=True)

# ---- P3: CV 必要性 (高维下 naive 饱和, BPCE 仍区分) ----
print("=== P3 CV necessity (D=200, T=200) ===", flush=True)
p3 = []
for coupling in [0.0, 0.3, 0.6]:
    vals = {m: [] for m in METHODS}
    for rep in range(_SIM["repeats_P2_P6"]):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=_SIM["D"][3], coupling=coupling,
                                   phasic_frac=_SIM["phasic_frac"], snr=1.0,
                                   seed=RNG.randint(1e8), drift=0.0)
        o = measure(X, e)
        for m in METHODS: vals[m].append(o[m])
    row = dict(coupling=coupling, **{m: float(np.mean(vals[m])) for m in METHODS})
    p3.append(row)
    print(f"  c={coupling:.1f} naive={row['naive']:+.3f}(饱和) "
          f"BPCE={row['BPCE']:+.3f}(有区分)", flush=True)
res["P3"] = p3
# BPCE 在三档的区分度 vs naive 的区分度
res["P3_dynamic_range"] = {
    "naive": float(p3[-1]["naive"] - p3[0]["naive"]),
    "BPCE": float(p3[-1]["BPCE"] - p3[0]["BPCE"]),
}

# ---- P4: 噪声稳健 ----
print("=== P4 noise robustness (coupling=0.5) ===", flush=True)
p4 = []
for snr in _SIM["snr_grid"]:
    vals = []
    for rep in range(_SIM["repeats_P2_P6"]):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=_SIM["D"][1], coupling=0.5,
                                   phasic_frac=0.3, snr=snr,
                                   seed=RNG.randint(1e8), drift=0.0)
        vals.append(tb.bpce(X, e, k=K, alpha=ALPHA, seed=SEED))
    row = dict(snr=snr, BPCE=float(np.mean(vals)), BPCE_sd=float(np.std(vals)))
    p4.append(row)
    print(f"  snr={snr:.1f} BPCE={row['BPCE']:+.3f}±{row['BPCE_sd']:.3f}", flush=True)
res["P4"] = p4

# ---- P5: 非线性稳健 ----
print("=== P5 nonlinearity robustness ===", flush=True)
p5 = []
for nl in [False, True]:
    for coupling in [0.0, 0.6]:
        vals = []
        for rep in range(_SIM["repeats_P2_P6"]):
            X, e, _ = tb.simulate_pair(T=_SIM["T"], D=_SIM["D"][1], coupling=coupling,
                                       phasic_frac=_SIM["phasic_frac"], snr=1.0,
                                       seed=RNG.randint(1e8), drift=0.0,
                                       nonlinear=nl)
            vals.append(tb.bpce(X, e, k=K, alpha=ALPHA, seed=SEED))
        row = dict(nonlinear=nl, coupling=coupling, BPCE=float(np.mean(vals)))
        p5.append(row)
        print(f"  nonlinear={nl} c={coupling:.1f} BPCE={row['BPCE']:+.3f}", flush=True)
res["P5"] = p5

# ---- P6: 循环移位时间锁定对照 ----
print("=== P6 circular-shift time-locking ===", flush=True)
p6 = []
for coupling, phasic_frac, label in [(0.6, 0.5, "strong_phasic"),
                                      (0.6, 0.1, "mostly_tonic"),
                                      (0.0, 0.3, "no_coupling")]:
    lags = [0, 20, 40, 60]
    acc = {l: [] for l in lags}
    for rep in range(_SIM["repeats_P2_P6"]):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=_SIM["D"][1], coupling=coupling,
                                   phasic_frac=phasic_frac, snr=1.0,
                                   seed=RNG.randint(1e8), drift=0.0)
        cs = tb.circular_shift_null(X, e, shifts=lags, k=K, alpha=ALPHA, seed=SEED)
        for l in lags: acc[l].append(cs[l])
    row = dict(label=label, coupling=coupling, phasic_frac=phasic_frac,
               curve={str(l): float(np.mean(acc[l])) for l in lags})
    row["shift_drop"] = row["curve"]["0"] - float(np.mean([row["curve"][str(l)] for l in lags[1:]]))
    p6.append(row)
    print(f"  {label:14s} lag0={row['curve']['0']:+.3f} "
          f"shifted≈{np.mean([row['curve'][str(l)] for l in lags[1:]]):+.3f} "
          f"drop={row['shift_drop']:+.3f}", flush=True)
res["P6"] = p6

res["runtime_s"] = float(time.time() - t0)
json.dump(res, open(_os.path.join(_RES,"_bpce_sim.json"), "w"), indent=1)
print(f"saved _bpce_sim.json in {time.time()-t0:.0f}s", flush=True)
