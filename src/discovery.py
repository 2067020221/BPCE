# -*- coding: utf-8 -*-
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
_FIG = _os.path.join(_ROOT, "figs")
"""真实数据: BPCE 双成分分解 -> ROR 应用.

检验:
  A. tonic / phasic 各自与 ROR 的关联 (pearson/spearman/置换)
  B. 双成分联合 Cox 模型 (tonic+phasic+药代+头动), 看 phasic 增量
  C. 跨图谱重测信度 (tonic/phasic)
  D. 与候选估计器家族对比 (C1=BPCE, cvR2, naive_corr, stability)
数据加载复用 _est_coupling 的同一管线, 保证与主结果可比.
"""
import numpy as np, json, warnings, time
warnings.filterwarnings("ignore")
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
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


t0 = time.time()
BASE = _os.path.join(_ROOT, 'data', 'data_anes'); ESC = BASE + '/esc'
import os, csv, pandas as pd
lor = {}
for r in csv.DictReader(open(BASE + '/LOR_ROR_Timing.csv')):
    ro = r['ROR time (TR in task3)'].strip()
    lor[r['Subject'].strip()] = int(ro) if ro.lstrip('-').isdigit() else None


def load(tdir):
    import os
    TS = BASE + '/ts/' + tdir
    subs = [f'sub-{i:02d}' for i in range(2, 31)]
    subs = [s for s in subs if s in lor and lor[s] is not None and
            all(os.path.exists(f'{TS}/{s}_task-imagery_run-{k}.tsv') and
                os.path.exists(f'{ESC}/{s}_task{k}_ESC.1D') for k in (2, 3))]
    raw, good = {}, None
    for s in subs:
        for run in (2, 3):
            d = pd.read_csv(f'{TS}/{s}_task-imagery_run-{run}.tsv', sep='\t', skiprows=1, header=None).values.astype(float)
            raw[(s, run)] = d
            g = np.isfinite(d).all(0); good = g if good is None else (good & g)
    idx = np.where(good)[0]; iu = np.triu_indices(len(idx), 1)
    fcw, ew, FD = {}, {}, {}
    for s in subs:
        fw, yy = [], []
        for run in (2, 3):
            d = raw[(s, run)][:, idx]; e = np.loadtxt(f'{ESC}/{s}_task{run}_ESC.1D'); Xw = []
            for a in range(0, len(d) - WIN + 1, STEP):
                w = d[a:a+60]; z = (w - w.mean(0)) / (w.std(0)+1e-8)
                Xw.append(np.corrcoef(z, rowvar=False)[iu])
            fw.append(np.array(Xw))
            yy.append(np.array([np.mean(e[a:a+WIN]) for a in range(0, len(e)-WIN+1, STEP)]))
        fcw[s] = np.vstack(fw); ew[s] = np.concatenate(yy)
        fm = f'{BASE}/motion/{s}_task-imagery_run-2_motion.tsv'
        try:
            md = pd.read_csv(fm, sep='\t'); FD[s] = float(np.nanmean(md.select_dtypes('number').values))
        except Exception: FD[s] = np.nan
    return subs, fcw, ew, FD


def naive_corr(X, e):
    Xc = X - X.mean(0); ec = e - e.mean()
    b = np.linalg.lstsq(Xc, ec, rcond=None)[0]
    return float(pearsonr(Xc @ b, e)[0])


def cvR2(X, e, k=K, alpha=ALPHA):
    pred = np.zeros(len(e))
    for a, b in KFold(k, shuffle=True, random_state=SEED).split(X):
        sc = StandardScaler().fit(X[a])
        pred[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return float(1 - np.sum((e-pred)**2)/np.sum((e-e.mean())**2))


res = {}
for label, td in [('GSR156_20', 'GSR_bp'), ('GSR256_17', 'GSR_bp_4S256Parcels')]:
    subs, fcw, ew, FD = load(td)
    Xall = np.vstack([fcw[s] for s in subs]); D = min(NPC, Xall.shape[1])
    pca = PCA(n_components=D, random_state=SEED).fit(Xall)
    Z = {s: pca.transform(fcw[s]) for s in subs}
    ror = np.array([lor[s] for s in subs], float)

    est = {}
    for s in subs:
        X, e = Z[s], ew[s]
        comp = tb.tonic_phasic(X, e, smooth_win=21, k=K, alpha=ALPHA, seed=SEED)
        cs = tb.circular_shift_null(X, e, k=K, alpha=ALPHA, seed=SEED)
        lags = sorted(cs)
        row = dict(
            BPCE=tb.bpce(X, e, k=K, alpha=ALPHA, seed=SEED),
            tonic=comp["tonic"], phasic=comp["phasic"],
            tonic_var=comp["tonic_var"], phasic_var=comp["phasic_var"],
            cvR2=cvR2(X, e), naive=naive_corr(X, e),
            shift_drop=cs[lags[0]] - float(np.mean([cs[k] for k in lags[1:]])),
            meanabs=float(pearsonr(np.mean(np.abs(X), 1), e)[0]),
        )
        est[s] = row
    names = ["BPCE", "tonic", "phasic", "cvR2", "naive", "meanabs", "shift_drop"]
    perf = {}
    for nm in names:
        v = np.array([est[s][nm] for s in subs])
        r, p = pearsonr(v, ror); sp, spp = spearmanr(v, ror)
        rng = np.random.RandomState(_S['subject_seed'])
        perm = np.array([abs(pearsonr(rng.permutation(v), ror)[0]) for _ in range(_S['permutation_draws_discovery'])])
        pp = float((perm >= abs(r)).mean())
        perf[nm] = dict(r=float(r), p=float(p), spearman=float(sp),
                        spearman_p=float(spp), perm_p=pp)
    res[label] = dict(n=len(subs), parcels=D, ror={s: int(lor[s]) for s in subs},
                      est=est, perf=perf,
                      fd={s: float(FD[s]) for s in subs},
                      pk_mean={s: float(ew[s].mean()) for s in subs},
                      pk_range={s: float(np.ptp(ew[s])) for s in subs})
    print(f"[{label}] n={len(subs)}", flush=True)
    for nm in names:
        v = perf[nm]
        print(f"  {nm:11s} r={v['r']:+.3f} p={v['p']:.4f} "
              f"sp={v['spearman']:+.3f} perm_p={v['perm_p']:.4f}", flush=True)

# 跨图谱重测: tonic/phasic
if all(k in res for k in ('GSR156_20', 'GSR256_17')):
    a, b = res['GSR156_20']['est'], res['GSR256_17']['est']
    common = sorted(set(a) & set(b))
    rt = {}
    for nm in ["BPCE", "tonic", "phasic", "shift_drop"]:
        va = np.array([a[s][nm] for s in common]); vb = np.array([b[s][nm] for s in common])
        r, p = pearsonr(va, vb)
        rt[nm] = dict(r=float(r), p=float(p))
    res['test_retest'] = dict(n=len(common), **rt)
    print(f"test-retest across atlases n={len(common)}: " +
          " ".join(f"{nm}={rt[nm]['r']:.3f}" for nm in rt), flush=True)

# 双成分联合 Cox (GSR156_20)
try:
    from statsmodels.duration.hazard_regression import PHReg
    d = res['GSR156_20']; subs = sorted(d['ror'])
    y = np.array([d['ror'][s] for s in subs], float)
    def zs(v): return (v - v.mean()) / (v.std() + 1e-8)
    ton = zs(np.array([d['est'][s]['tonic'] for s in subs]))
    pha = zs(np.array([d['est'][s]['phasic'] for s in subs]))
    pk = zs(np.array([d['pk_mean'][s] for s in subs]))
    fdv = zs(np.nan_to_num(np.array([d['fd'][s] for s in subs])))
    def harrell_c(risk, t):
        c = n = 0
        for i in range(len(t)):
            for j in range(len(t)):
                if t[i] < t[j]:
                    n += 1; c += (risk[i] > risk[j]) + 0.5*(risk[i] == risk[j])
        return c/n if n else 0.5
    specs = {
        'tonic_only': ton[:, None],
        'phasic_only': pha[:, None],
        'tonic_phasic': np.column_stack([ton, pha]),
        'tonic_phasic_pk': np.column_stack([ton, pha, pk]),
        'full': np.column_stack([ton, pha, pk, fdv]),
    }
    cox = {}
    for nm, Xc in specs.items():
        m = PHReg(y, Xc, status=np.ones(len(y))).fit()
        hrs = [float(np.exp(v)) for v in m.params]
        pvs = [float(v) for v in m.pvalues]
        ci = float(harrell_c(Xc[:, 0]*m.params[0], y))
        cox[nm] = dict(hr=hrs, p=pvs, c_index=ci)
        print(f"COX {nm:18s} HR={[round(h,3) for h in hrs]} "
              f"p={[round(p,4) for p in pvs]} C={ci:.3f}", flush=True)
    res['cox'] = cox
except Exception as e:
    res['cox'] = dict(error=str(e)[:200])
    print('cox fail', str(e)[:150], flush=True)

res['runtime_s'] = float(time.time() - t0)
json.dump(res, open(_os.path.join(_RES,'_bpce_real.json'), 'w'), indent=1)
print(f"saved _bpce_real.json in {time.time()-t0:.0f}s", flush=True)
