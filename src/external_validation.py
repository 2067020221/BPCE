# -*- coding: utf-8 -*-
"""BPCE strict external replication on Jang et al. (Nat Commun 2024) Dataset-2.

Independent cohort: n=26, 5576 TRs, 450 ROI GSR BOLD (Figshare 26367193),
per-TR propofol effect-site concentration from Nature Source Data
(41467_2024_53299_MOESM4_ESM.xlsb, 'Supplementary Fig 3').
"""
import os, sys, json, time, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import IncrementalPCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import bpce_toolbox as tb
from config import load_config
_CFG = load_config()
_W = _CFG["windows"]
_S = _CFG["statistics"]
_SIM = _CFG["simulation"]
WIN, STEP, NPC, ALPHA, K, SEED = (_W["length_TR"], _W["step_TR"], _W["pca_components"],
                                  _W["ridge_alpha"], _W["folds"], _W["fold_seed"])


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, 'data', 'data_ext_jang2024')
MAT = os.path.join(EXT, 'Dataset-2__GSR_verified.mat')
RES = os.path.join(ROOT, 'results', '_bpce_ext_jang2024.json')

# window/PCA parameters loaded from config.json
# estimator parameters loaded from config.json

t0 = time.time()
print('loading MAT...', flush=True)
try:
    import scipy.io as sio
    m = sio.loadmat(MAT, variable_names=None)
    keys = [k for k in m if not k.startswith('__')]
    print('v5 keys:', keys, flush=True)
    raw = m[keys[0]]
except Exception as e:
    print('v5 load failed:', str(e)[:200], 'trying h5py', flush=True)
    import h5py
    with h5py.File(MAT, 'r') as f:
        keys = list(f.keys())
        print('h5 keys:', keys, flush=True)
        d = f[keys[0]]
        print('h5 shape/dtype:', d.shape, d.dtype, flush=True)
        raw = d[()]

raw = np.asarray(raw)
print('raw shape/dtype:', raw.shape, raw.dtype, flush=True)

z = np.load(os.path.join(EXT, 'Dataset2_ESC_beh.npz'), allow_pickle=True)
subs, esc_all = list(z['subjects']), z['esc'].astype(float)
tvec = z['t'].astype(float)
print('ESC:', esc_all.shape, 'subs:', subs, flush=True)

# normalize BOLD to (nsub, T, 450)
if raw.ndim == 3:
    sh = raw.shape
    if sh[0] == len(subs):
        BOLD = raw
    elif sh[-1] == len(subs):
        BOLD = np.moveaxis(raw, -1, 0)
    elif sh[1] == len(subs):
        BOLD = np.moveaxis(raw, 1, 0)
    else:
        raise ValueError(f'cannot map subject axis: {sh}')
elif raw.ndim == 2:
    raise ValueError('2D MAT needs manual reshape')
else:
    raise ValueError('unexpected ndim')
# ensure (nsub, T, ROI)
if BOLD.shape[1] != esc_all.shape[0] and BOLD.shape[2] == esc_all.shape[0]:
    BOLD = np.swapaxes(BOLD, 1, 2)
print('BOLD aligned:', BOLD.shape, flush=True)
assert BOLD.shape[0] == len(subs)
T = min(BOLD.shape[1], esc_all.shape[0])
BOLD = BOLD[:, :T, :].astype(np.float32)
esc_all = esc_all[:T, :]
nroi = BOLD.shape[2]
iu = np.triu_indices(nroi, 1)
D = len(iu[0])
print(f'T={T} ROI={nroi} FC features={D}', flush=True)

# sliding-window FC
fcw, ew = {}, {}
for k, s in enumerate(subs):
    d = BOLD[k]
    Xw, ew_k = [], []
    for a in range(0, T - WIN + 1, STEP):
        w = d[a:a + WIN]
        if not np.isfinite(w).all():
            continue  # exclude windows with truncated/missing TRs; no imputation
        w = (w - w.mean(0)) / (w.std(0) + 1e-8)
        c = np.corrcoef(w, rowvar=False)[iu]
        Xw.append(c)
        ew_k.append(float(np.mean(esc_all[a:a + WIN, k])))
    fcw[s] = np.asarray(Xw, dtype=np.float32)
    ew[s] = np.asarray(ew_k, dtype=float)
    assert np.isfinite(fcw[s]).all() and np.isfinite(ew[s]).all()
print('windows per subject:', {s: len(ew[s]) for s in subs}, flush=True)

# incremental PCA on FC features (same unsupervised pooling as main analysis;
# IncrementalPCA avoids materializing the full 100k-feature matrix in memory)
ipca = IncrementalPCA(n_components=NPC, batch_size=128)
for s in subs:
    ipca.partial_fit(fcw[s])
Z = {s: ipca.transform(fcw[s]) for s in subs}
print('PCA done', round(time.time() - t0), 's', flush=True)

def naive_corr(X, e):
    Xc = X - X.mean(0); ec = e - e.mean()
    b = np.linalg.lstsq(Xc, ec, rcond=None)[0]
    return float(pearsonr(Xc @ b, e)[0])

def cvR2(X, e, k=K, alpha=ALPHA):
    pred = np.zeros(len(e))
    for a, b in KFold(k, shuffle=True, random_state=SEED).split(X):
        sc = StandardScaler().fit(X[a])
        pred[b] = Ridge(alpha=alpha).fit(sc.transform(X[a]), e[a]).predict(sc.transform(X[b]))
    return float(1 - np.sum((e - pred) ** 2) / np.sum((e - e.mean()) ** 2))

est = {}
for s in subs:
    X, e = Z[s], ew[s]
    cs = tb.circular_shift_null(X, e, shifts=[0, 20, 40, 60, 120],
                                k=K, alpha=ALPHA, seed=SEED)
    lags = sorted(cs)
    est[s] = dict(
        BPCE=tb.bpce(X, e, k=K, alpha=ALPHA, seed=SEED),
        cvR2=cvR2(X, e),
        naive=naive_corr(X, e),
        meanabs=float(pearsonr(np.mean(np.abs(X), 1), e)[0]),
        shift_drop=cs[lags[0]] - float(np.mean([cs[k] for k in lags[1:]])),
        shift={str(k): v for k, v in cs.items()},
        esc_mean=float(e.mean()), esc_ptp=float(np.ptp(e)),
        max_esc=float(esc_all[:, subs.index(s)].max()),
        t_peak=float(tvec[int(np.argmax(esc_all[:, subs.index(s)]))]),
        t_90=float(tvec[int(np.argmax(esc_all[:, subs.index(s)] >= 0.9 * esc_all[:, subs.index(s)].max()))]),
    )
    print(f'  {s}: BPCE={est[s]["BPCE"]:+.3f} naive={est[s]["naive"]:+.3f} '
          f'cvR2={est[s]["cvR2"]:+.3f} maxESC={est[s]["max_esc"]:.1f}', flush=True)

names = ['BPCE', 'cvR2', 'naive', 'meanabs', 'shift_drop']
v = {nm: np.array([est[s][nm] for s in subs]) for nm in names}
clin = {nm: np.array([est[s][nm] for s in subs]) for nm in ['max_esc', 't_90']}

# group-level tests: one-sample vs 0 (estimator detects coupling) and permutation
group = {}
rng = np.random.RandomState(SEED)
for nm in names:
    x = v[nm]
    t_stat = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)) + 1e-12))
    # One-sample sign-flip null: permuting x itself leaves its mean invariant.
    signs = rng.choice([-1.0, 1.0], size=(_S['permutation_draws_discovery'], len(x)))
    perm_means = (signs * x).mean(axis=1)
    group[nm] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), t=t_stat,
                     p_vs_zero=float(2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / np.sqrt(2))))),
                     perm_p=float((np.abs(perm_means) >= abs(x.mean())).mean()),
                     frac_positive=float((x > 0).mean()))
    print(f'GROUP {nm:11s} mean={x.mean():+.3f} t={t_stat:+.2f} perm_p={group[nm]["perm_p"]:.4f}', flush=True)

# association with anesthetic dose requirement and induction timing
assoc = {}
for cnm, y in clin.items():
    assoc[cnm] = {}
    for nm in names:
        r, p = pearsonr(v[nm], y); sp, spp = spearmanr(v[nm], y)
        pr = np.array([abs(pearsonr(rng.permutation(v[nm]), y)[0]) for _ in range(_S['permutation_draws_discovery'])])
        assoc[cnm][nm] = dict(r=float(r), p=float(p), spearman=float(sp),
                              spearman_p=float(spp), perm_p=float((pr >= abs(r)).mean()))
    print(f'ASSOC {cnm}: BPCE r={assoc[cnm]["BPCE"]["r"]:+.3f} p={assoc[cnm]["BPCE"]["p"]:.4f} '
          f'perm_p={assoc[cnm]["BPCE"]["perm_p"]:.4f}', flush=True)

# shift curve group mean
shifts = sorted(est[subs[0]]['shift'].keys(), key=int)
shift_curve = {k: float(np.mean([est[s]['shift'][k] for s in subs])) for k in shifts}
print('shift curve:', {k: round(v, 3) for k, v in shift_curve.items()}, flush=True)

out = dict(cohort='Jang2024_Dataset2', n=len(subs), subs=subs, T=T, roi=nroi,
           win=WIN, step=STEP, npc=NPC, k=K, alpha=ALPHA, seed=SEED,
           group=group, assoc=assoc, shift_curve=shift_curve, est=est,
           runtime_s=float(time.time() - t0))
json.dump(out, open(RES, 'w', encoding='utf-8'), indent=1)
print('SAVED', RES, round(time.time() - t0), 's', flush=True)
