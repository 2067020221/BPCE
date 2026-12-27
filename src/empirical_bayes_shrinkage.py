# -*- coding: utf-8 -*-
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
_FIG = _os.path.join(_ROOT, "figs")
"""层级收缩 BPCE (empirical-Bayes shrinkage) —— 针对 n=20 的真实方法增量.

动机: 现有 BPCE 是两阶段 plug-in: 每个被试独立估计 theta_i = BPCE_i,
再与 ROR 相关。每个 theta_i 有抽样方差 s_i^2 (bootstrap/KFold 估计),
在小样本下噪声会稀释被试间相关。经验贝叶斯 (James-Stein / normal-normal)
把 theta_i 向群体均值收缩, 降低均方误差, 稳定排序:

    theta_i^EB = mu + (1 - B_i)(theta_i - mu),
    B_i = s_i^2 / (s_i^2 + tau^2),   tau^2 = 群体真实方差 (矩估计)

检验:
  S1 每个被试 BPCE 的 bootstrap SE
  S2 EB 收缩后与 ROR 的相关 vs 原始 (r 绝对值, p, 置换 p)
  S3 双图谱复现
  S4 LOO 稳定性
若 EB 提升或持平, 作为正面方法增量保留; 若下降, 如实记录。
"""
import numpy as np, json, warnings, time, csv, os
warnings.filterwarnings("ignore")
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pandas as pd
import bpce_toolbox as tb
# 路径自定位: 无论从哪个工作目录运行, 都指向项目根下的 results/ 与 figs/

t0 = time.time()
BASE = _os.path.join(_ROOT, 'data', 'data_anes'); ESC = BASE + '/esc'
lor = {}
for r in csv.DictReader(open(BASE + '/LOR_ROR_Timing.csv')):
    ro = r['ROR time (TR in task3)'].strip()
    lor[r['Subject'].strip()] = int(ro) if ro.lstrip('-').isdigit() else None


def load(tdir):
    TS = BASE + '/ts/' + tdir
    subs = [f'sub-{i:02d}' for i in range(2, 31)]
    subs = [s for s in subs if s in lor and lor[s] is not None and
            all(os.path.exists(f'{TS}/{s}_task-imagery_run-{k}.tsv') and
                os.path.exists(f'{ESC}/{s}_task{k}_ESC.1D') for k in (2, 3))]
    raw, good = {}, None
    for s in subs:
        for run in (2, 3):
            d = pd.read_csv(f'{TS}/{s}_task-imagery_run-{run}.tsv', sep='\t', skiprows=1, header=None).values.astype(float)
            raw[(s, run)] = d if False else d
            g = np.isfinite(d).all(0); good = g if good is None else (good & g)
    idx = np.where(good)[0]; iu = np.triu_indices(len(idx), 1)
    fcw, ew, FD = {}, {}, {}
    for s in subs:
        fw, yy = [], []
        for run in (2, 3):
            d = raw[(s, run)][:, idx]; e = np.loadtxt(f'{ESC}/{s}_task{run}_ESC.1D')
            Xw = []
            for a in range(0, len(d) - 60 + 1, 20):
                w = d[a:a+60]; z = (w - w.mean(0)) / (w.std(0)+1e-8)
                Xw.append(np.corrcoef(z, rowvar=False)[iu])
            fw.append(np.array(Xw))
            yy.append(np.array([np.mean(e[a:a+60]) for a in range(0, len(e)-60+1, 20)]))
        fcw[s] = np.vstack(fw); ew[s] = np.concatenate(yy)
        fm = f'{BASE}/motion/{s}_task-imagery_run-2_motion.tsv'
        try:
            md = pd.read_csv(fm, sep='\t'); FD[s] = float(np.nanmean(md.select_dtypes('number').values))
        except Exception:
            FD[s] = np.nan
    return subs, fcw, ew, FD


def boot_se_bpce(X, e, B=100, seed=0):
    """Bootstrap SE of a subject's BPCE by resampling windows (rows)."""
    rng = np.random.RandomState(seed)
    T = len(e); vals = []
    for b in range(B):
        idx = rng.randint(0, T, T)
        if np.std(e[idx]) < 1e-8:
            continue
        vals.append(tb.bpce(X[idx], e[idx], k=5, alpha=100.0, seed=0))
    return float(np.std(vals))


def eb_shrink(theta, se):
    """Normal-normal empirical Bayes shrinkage with moment estimate of tau^2."""
    theta = np.asarray(theta, float); se = np.asarray(se, float)
    mu = np.mean(theta)
    s2 = se ** 2
    # moment estimate of between-subject true variance
    tau2 = max(np.var(theta) - np.mean(s2), 0.0)
    B = s2 / (s2 + tau2 + 1e-12)
    return mu + (1 - B) * (theta - mu), dict(mu=float(mu), tau2=float(tau2), B=B.tolist())


def corr_perm(v, ror, seed=0, nperm=5000):
    r, p = pearsonr(v, ror); sp, spp = spearmanr(v, ror)
    rng = np.random.RandomState(seed)
    perm = np.array([abs(pearsonr(rng.permutation(v), ror)[0]) for _ in range(nperm)])
    return dict(r=float(r), p=float(p), spearman=float(sp), spearman_p=float(spp),
                perm_p=float((perm >= abs(r)).mean()))


res = {}
for label, td in [('GSR156_20', 'GSR_bp'), ('GSR256_17', 'GSR_bp_4S256Parcels')]:
    subs, fcw, ew, FD = load(td)
    Xall = np.vstack([fcw[s] for s in subs]); D = min(60, Xall.shape[1])
    pca = PCA(n_components=D, random_state=0).fit(Xall)
    Z = {s: pca.transform(fcw[s]) for s in subs}
    ror = np.array([lor[s] for s in subs], float)
    theta, se = [], []
    for s in subs:
        th = tb.bpce(Z[s], ew[s], k=5, alpha=100.0, seed=0)
        theta.append(th)
        se.append(boot_se_bpce(Z[s], ew[s], B=100, seed=0))
    theta = np.array(theta); se = np.array(se)
    shr, info = eb_shrink(theta, se)
    perf = {
        'BPCE_raw': corr_perm(theta, ror, seed=0),
        'BPCE_EB': corr_perm(shr, ror, seed=0),
    }
    # LOO: recompute correlation dropping each subject
    loo_raw, loo_eb = [], []
    for i in range(len(subs)):
        m = np.arange(len(subs)) != i
        loo_raw.append(pearsonr(theta[m], ror[m])[0])
        loo_eb.append(pearsonr(shr[m], ror[m])[0])
    perf['LOO_raw_sign_consistent'] = int(sum(np.sign(v) == np.sign(perf['BPCE_raw']['r']) for v in loo_raw))
    perf['LOO_eb_sign_consistent'] = int(sum(np.sign(v) == np.sign(perf['BPCE_EB']['r']) for v in loo_eb))
    res[label] = dict(n=len(subs), theta=theta.tolist(), se=se.tolist(),
                      shrunk=shr.tolist(), eb_info=info, perf=perf,
                      ror={s: int(lor[s]) for s in subs})
    print(f"[{label}] n={len(subs)} tau2={info['tau2']:.4f} mean_B={np.mean(info['B']):.3f}", flush=True)
    for nm in ['BPCE_raw', 'BPCE_EB']:
        v = perf[nm]
        print(f"  {nm:10s} r={v['r']:+.3f} p={v['p']:.4f} sp={v['spearman']:+.3f} perm_p={v['perm_p']:.4f}", flush=True)
    print(f"  LOO sign consistent: raw={perf['LOO_raw_sign_consistent']}/{len(subs)} eb={perf['LOO_eb_sign_consistent']}/{len(subs)}", flush=True)

# 跨图谱: EB 版本是否更稳
if all(k in res for k in ('GSR156_20', 'GSR256_17')):
    a, b = res['GSR156_20'], res['GSR256_17']
    common = sorted(set(a['ror']) & set(b['ror']))
    ia = [list(a['ror']).index(s) for s in common]
    ib = [list(b['ror']).index(s) for s in common]
    rt = {}
    for nm in ['theta', 'shrunk']:
        va = np.array(a[nm])[ia]; vb = np.array(b[nm])[ib]
        r, p = pearsonr(va, vb)
        rt[nm] = dict(r=float(r), p=float(p))
    res['cross_atlas_test_retest'] = rt
    print(f"cross-atlas test-retest: raw={rt['theta']['r']:.3f} EB={rt['shrunk']['r']:.3f}", flush=True)

res['runtime_s'] = float(time.time() - t0)
json.dump(res, open(_os.path.join(_RES,'_bpce_shrink.json'), 'w'), indent=1)
print(f"saved _bpce_shrink.json in {time.time()-t0:.0f}s", flush=True)
