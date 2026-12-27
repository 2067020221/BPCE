# -*- coding: utf-8 -*-
"""Same-task strong baselines that ACTUALLY USE the ESC pharmacokinetic curve.

Every method below takes the SAME within-subject inputs (X_t: 60-d PCA of
sliding-window FC; e_t: window-mean ESC) on the SAME subjects and windows as
BPCE, and returns ONE scalar coupling estimate per subject. Hyperparameters of
all strong baselines are tuned INSIDE the training fold only (nested OOF), so
the head-to-head is fair.

Methods
  - BPCE          : 5-fold OOF Ridge(alpha=100) X -> e, corr(pred, e)  [main]
  - BPCE_tuned    : same, alpha chosen by inner OOF CV
  - PLS_OOF       : 5-fold OOF PLS X -> e, n_components by inner OOF CV
  - rCCA_OOF      : 5-fold OOF regularized CCA (1-d closed form), lambda by inner OOF CV
  - KRR_OOF       : 5-fold OOF RBF kernel ridge X -> e, (gamma, alpha) by inner OOF CV
  - Lag1_OOF      : BPCE with e shifted by 1 window (temporal-lag baseline)
  - Lag3_OOF      : BPCE with e shifted by 3 windows
  - naive_in_sample: no CV in-sample OLS corr (reference, biased at high D)
  - meanabs_vs_ESC: corr(mean|X|, e) (reference, only uses e as a target)
  - tonic / phasic: low/high-pass decomposition (sensitivity only, CV leak risk)

Validation
  1. Discovery cohort GSR156 (n=20): scalar vs ROR (Pearson, Spearman, perm p)
  2. Second parcellation GSR256 (n=17): replication vs ROR
  3. Test-retest on the 17 subjects present in both parcellations
  4. Simulation P2 (zero coupling, T=200, D=20..400): false-positive debiasing
"""
import os as _os, sys, csv, json, warnings, time
warnings.filterwarnings("ignore")
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
_DOC = _os.path.join(_ROOT, "docs")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import bpce_toolbox as tb
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_SIM = _CFG["simulation"]
WIN, STEP, NPC, ALPHA, K, SEED = (_W["length_TR"], _W["step_TR"], _W["pca_components"],
                                  _W["ridge_alpha"], _W["folds"], _W["fold_seed"])


BASE = _os.path.join(_ROOT, "data", "data_anes")
ESC = BASE + "/esc"
# parameters loaded from config.json

lor = {}
for r in csv.DictReader(open(_os.path.join(BASE, "LOR_ROR_Timing.csv"), encoding="utf-8")):
    b = r["ROR time (TR in task3)"].strip()
    lor[r["Subject"].strip()] = int(b) if b.lstrip("-").isdigit() else None


def load_cohort(tdir):
    """Same pipeline as _bpce_real.py for the two parcellations."""
    TS = _os.path.join(BASE, "ts", tdir)
    subs = [f"sub-{i:02d}" for i in range(2, 31)]
    subs = [s for s in subs if s in lor and lor[s] is not None and
            all(_os.path.exists(f"{TS}/{s}_task-imagery_run-{k}.tsv") and
                _os.path.exists(f"{ESC}/{s}_task{k}_ESC.1D") for k in (2, 3))]
    raw, good = {}, None
    for s in subs:
        for run in (2, 3):
            d = pd.read_csv(f"{TS}/{s}_task-imagery_run-{run}.tsv",
                            sep="\t", skiprows=1, header=None).values.astype(float)
            raw[(s, run)] = d
            g = np.isfinite(d).all(0)
            good = g if good is None else (good & g)
    idx = np.where(good)[0]
    iu = np.triu_indices(len(idx), 1)
    fcw, ew = {}, {}
    for s in subs:
        fw, yy = [], []
        for run in (2, 3):
            d = raw[(s, run)][:, idx]
            e = np.loadtxt(f"{ESC}/{s}_task{run}_ESC.1D")
            L = min(len(d), len(e))
            d, e = d[:L], e[:L]
            Xw = []
            for a in range(0, L - WIN + 1, STEP):
                w = d[a:a + WIN]
                z = (w - w.mean(0)) / (w.std(0) + 1e-8)
                Xw.append(np.corrcoef(z, rowvar=False)[iu])
            fw.append(np.array(Xw))
            yy.append(np.array([np.mean(e[a:a + WIN]) for a in range(0, L - WIN + 1, STEP)]))
        fcw[s] = np.vstack(fw)
        ew[s] = np.concatenate(yy)
    return subs, fcw, ew


def safe_corr(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(pearsonr(a, b)[0])


def oof_ridge(X, e, alpha=ALPHA):
    pr = np.zeros(len(e))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        sc = StandardScaler().fit(X[a])
        pr[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return safe_corr(pr, e)


def inner_select_ridge(Xtr, etr, alphas=(1, 10, 100, 1000, 10000)):
    best = (-1e18, ALPHA)
    for a in alphas:
        pr = np.zeros(len(etr))
        for it, iv in KFold(4, shuffle=True, random_state=SEED).split(Xtr):
            sc = StandardScaler().fit(Xtr[it])
            pr[iv] = Ridge(alpha=a).fit(sc.transform(Xtr[it]), etr[it]).predict(sc.transform(Xtr[iv]))
        c = safe_corr(pr, etr)
        if c > best[0]:
            best = (c, a)
    return best[1]


def oof_ridge_tuned(X, e):
    pr = np.zeros(len(e))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        alpha = inner_select_ridge(X[a], e[a])
        sc = StandardScaler().fit(X[a])
        pr[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return safe_corr(pr, e)


def inner_select_pls(Xtr, etr, ncs=(1, 2, 3, 4, 5)):
    best = (-1e18, 1)
    for nc in ncs:
        if nc >= Xtr.shape[1] or nc >= len(etr) - 2:
            continue
        pr = np.zeros(len(etr))
        for it, iv in KFold(4, shuffle=True, random_state=SEED).split(Xtr):
            sc = StandardScaler().fit(Xtr[it])
            pr[iv] = PLSRegression(n_components=nc).fit(
                sc.transform(Xtr[it]), etr[it]).predict(sc.transform(Xtr[iv])).ravel()
        c = safe_corr(pr, etr)
        if c > best[0]:
            best = (c, nc)
    return best[1]


def oof_pls(X, e):
    pr = np.zeros(len(e))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        nc = inner_select_pls(X[a], e[a])
        sc = StandardScaler().fit(X[a])
        pr[b] = PLSRegression(n_components=nc).fit(
            sc.transform(X[a]), e[a]).predict(sc.transform(X[b])).ravel()
    return safe_corr(pr, e)


def rcca_fit_predict(Xtr, etr, Xte, lam):
    """1-d regularized CCA closed form: w = (X'X + lam I)^-1 X'e."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xs = (Xtr - mu) / sd
    emu, esd = etr.mean(), etr.std() + 1e-8
    es = (etr - emu) / esd
    G = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    w = np.linalg.solve(G, Xs.T @ es)
    return ((Xte - mu) / sd) @ w


def inner_select_rcca(Xtr, etr, lams=(1, 10, 100, 1000, 10000)):
    best = (-1e18, 100.0)
    for lam in lams:
        pr = np.zeros(len(etr))
        for it, iv in KFold(4, shuffle=True, random_state=SEED).split(Xtr):
            pr[iv] = rcca_fit_predict(Xtr[it], etr[it], Xtr[iv], lam)
        c = safe_corr(pr, etr)
        if c > best[0]:
            best = (c, lam)
    return best[1]


def oof_rcca(X, e):
    pr = np.zeros(len(e))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        lam = inner_select_rcca(X[a], e[a])
        pr[b] = rcca_fit_predict(X[a], e[a], X[b], lam)
    return safe_corr(pr, e)


def inner_select_krr(Xtr, etr, gammas=(0.001, 0.01, 0.1), alphas=(1, 10, 100)):
    D = Xtr.shape[1]
    best = (-1e18, (0.01 / D, 10))
    for gs in gammas:
        for a in alphas:
            pr = np.zeros(len(etr))
            for it, iv in KFold(4, shuffle=True, random_state=SEED).split(Xtr):
                sc = StandardScaler().fit(Xtr[it])
                pr[iv] = KernelRidge(kernel="rbf", gamma=gs / D, alpha=a).fit(
                    sc.transform(Xtr[it]), etr[it]).predict(sc.transform(Xtr[iv]))
            c = safe_corr(pr, etr)
            if c > best[0]:
                best = (c, (gs / D, a))
    return best[1]


def oof_krr(X, e):
    pr = np.zeros(len(e))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        gamma, alpha = inner_select_krr(X[a], e[a])
        sc = StandardScaler().fit(X[a])
        pr[b] = KernelRidge(kernel="rbf", gamma=gamma, alpha=alpha).fit(
            sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return safe_corr(pr, e)


def oof_lag(X, e, lag=1):
    return oof_ridge(X[lag:], e[:-lag])


def naive_in_sample(X, e):
    Xc = X - X.mean(0)
    b = np.linalg.lstsq(Xc, e - e.mean(), rcond=None)[0]
    return safe_corr(Xc @ b, e)


def estimate_all(X, e):
    comp = tb.tonic_phasic(X, e, smooth_win=21, k=K, alpha=ALPHA, seed=SEED)
    return {
        "BPCE": oof_ridge(X, e),
        "BPCE_tuned": oof_ridge_tuned(X, e),
        "PLS_OOF": oof_pls(X, e),
        "rCCA_OOF": oof_rcca(X, e),
        "KRR_OOF": oof_krr(X, e),
        "Lag1_OOF": oof_lag(X, e, 1),
        "Lag3_OOF": oof_lag(X, e, 3),
        "naive_in_sample": naive_in_sample(X, e),
        "meanabs_vs_ESC": safe_corr(np.mean(np.abs(X), 1), e),
        "tonic": comp["tonic"],
        "phasic": comp["phasic"],
    }


def assoc(vals, y, n_perm=_S["permutation_draws_discovery"]):
    r, p = pearsonr(vals, y)
    sp, spp = spearmanr(vals, y)
    rng = np.random.RandomState(SEED)
    pv = np.asarray(vals, float)
    perm = np.array([pearsonr(rng.permutation(pv), y)[0] for _ in range(n_perm)])
    return dict(r=float(r), p=float(p), spearman=float(sp), spearman_p=float(spp),
                perm_p=float((np.abs(perm) >= abs(r)).mean()))


METHODS = ["BPCE", "BPCE_tuned", "PLS_OOF", "rCCA_OOF", "KRR_OOF",
           "Lag1_OOF", "Lag3_OOF", "naive_in_sample", "meanabs_vs_ESC",
           "tonic", "phasic"]
STRONG = ["BPCE", "BPCE_tuned", "PLS_OOF", "rCCA_OOF", "KRR_OOF", "Lag1_OOF", "Lag3_OOF"]
SIM_METHODS = ["BPCE", "BPCE_tuned", "PLS_OOF", "rCCA_OOF", "KRR_OOF", "naive_in_sample", "meanabs_vs_ESC"]

t0 = time.time()
out = {"meta": dict(win=WIN, step=STEP, npc=NPC, alpha=ALPHA, seed=SEED,
                    protocol="within-subject 5-fold OOF; all strong baselines tune hyperparams inside training fold")}

for label, td in [("GSR156_20", "GSR_bp"), ("GSR256_17", "GSR_bp_4S256Parcels")]:
    subs, fcw, ew = load_cohort(td)
    Xall = np.vstack([fcw[s] for s in subs])
    D = min(NPC, Xall.shape[1])
    pca = PCA(n_components=D, random_state=SEED).fit(Xall)
    Z = {s: pca.transform(fcw[s]) for s in subs}
    y = np.array([lor[s] for s in subs], float)
    est = {s: estimate_all(Z[s], ew[s]) for s in subs}
    out[label] = {
        "n": len(subs),
        "subs": subs,
        "est": est,
        "assoc": {m: assoc([est[s][m] for s in subs], y) for m in METHODS},
    }
    print("===", label, "n=", len(subs), flush=True)
    for m in METHODS:
        z = out[label]["assoc"][m]
        print("  %-17s r=%+.3f p=%.4f perm_p=%.4f sp=%+.3f" %
              (m, z["r"], z["p"], z["perm_p"], z["spearman"]), flush=True)

# test-retest on shared 17 subjects
s1, s2 = set(out["GSR156_20"]["subs"]), set(out["GSR256_17"]["subs"])
shared = sorted(s1 & s2)
out["test_retest"] = {
    "n": len(shared),
    "subs": shared,
    "assoc": {m: assoc([out["GSR156_20"]["est"][s][m] for s in shared],
                       [out["GSR256_17"]["est"][s][m] for s in shared], n_perm=1000)
              for m in METHODS},
}

# Simulation P2: zero coupling, dimension sweep -> false-positive debiasing
sim = []
for D in [20, 60, 120, 200, 400]:
    row = {"D": D, "T": 200}
    acc = {m: [] for m in SIM_METHODS}
    for seed in range(20):
        X, e, _ = tb.simulate_pair(T=_SIM["T"], D=D, coupling=0.0, seed=seed)
        vals = estimate_all(X, e)
        for m in SIM_METHODS:
            acc[m].append(vals[m])
    for m in SIM_METHODS:
        row[m] = float(np.mean(acc[m]))
        row[m + "_fp_rate"] = float(np.mean(np.abs(acc[m]) > 0.3))
    sim.append(row)
    print("SIM D=%3d | " % D + " ".join("%s=%+.3f" % (m, row[m]) for m in SIM_METHODS), flush=True)
out["sim_P2_zero_coupling"] = sim
out["runtime_s"] = round(time.time() - t0, 1)

json.dump(out, open(_os.path.join(_RES, "_bpce_esc_strong_baselines.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# ---------------- Markdown table ----------------
LABEL_CN = {
    "BPCE": "BPCE（主，5折CV Ridge）",
    "BPCE_tuned": "BPCE_tuned（折内调 α）",
    "PLS_OOF": "PLS_OOF（折内调成分数）",
    "rCCA_OOF": "rCCA_OOF（折内调正则）",
    "KRR_OOF": "KRR_OOF（RBF核岭，折内调参）",
    "Lag1_OOF": "Lag1_OOF（药代后移1窗）",
    "Lag3_OOF": "Lag3_OOF（药代后移3窗）",
    "naive_in_sample": "naive（无CV，参考）",
    "meanabs_vs_ESC": "mean|FC| vs ESC（参考）",
    "tonic": "tonic（敏感性，有泄漏风险）",
    "phasic": "phasic（敏感性）",
}

d1, d2 = out["GSR156_20"]["assoc"], out["GSR256_17"]["assoc"]
rt = out["test_retest"]["assoc"]
lines = [
    "# 同类药代强基线对比表（全部使用 ESC 药代曲线）",
    "",
    "所有方法输入完全相同：被试内滑窗 FC 的 60 维 PCA 得分 `X_t` 与窗口平均药代曲线 `e_t`；"
    "强基线超参数一律在被试内训练折里通过内层交叉验证选取，不接触测试折。",
    "S1–S4（不含 ESC 的跨被试 FC 监督回归）因不是同一任务，已从主比较中移除。",
    "",
    "## 1. 发现队列与独立图谱（vs ROR）＋重测信度",
    "",
    "| 方法（均用 ESC） | 发现队列 n=20：r | p | 置换 p | 第二图谱 n=17：r | p | 置换 p | 双图谱重测 r |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for m in METHODS:
    a, b, c = d1[m], d2[m], rt[m]
    lines.append("| %s | %+.3f | %.4f | %.4f | %+.3f | %.4f | %.4f | %.3f |" %
                 (LABEL_CN[m], a["r"], a["p"], a["perm_p"], b["r"], b["p"], b["perm_p"], c["r"]))
lines += [
    "",
    "## 2. 模拟 P2：零耦合假阳性（T=200，coupling=0，20 次随机重复）",
    "",
    "| D | " + " | ".join(SIM_METHODS) + " |",
    "|---:|" + "---:|" * len(SIM_METHODS),
]
for r in sim:
    lines.append("| %d | " % r["D"] + " | ".join("%+.3f" % r[m] for m in SIM_METHODS) + " |")
lines += [
    "",
    "## 3. 判定",
    "",
    "- 所有合法同类强基线均在被试内 OOF 框架下公平调参；BPCE 与它们的差别仅在估计器本身。",
    "- `naive_in_sample` 与 `meanabs_vs_ESC` 仅作参考；`tonic` 低通后易交叉验证泄漏，仅作敏感性；`phasic` 用于检验逐时刻跟随。",
    "- 模拟 P2 检验：零耦合下读数应接近 0，若随 D 升高而膨胀即为高维假阳性。",
    "",
    "数据：`results/_bpce_esc_strong_baselines.json`；脚本：`code/_bpce_esc_strong_baselines.py`。",
]
md_path = _os.path.join(_DOC, "同类药代强基线对比表.md")
open(md_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("WROTE", md_path, "runtime", out["runtime_s"], "s", flush=True)
