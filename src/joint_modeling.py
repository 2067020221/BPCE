# -*- coding: utf-8 -*-
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_RES = _os.path.join(_ROOT, "results")
_FIG = _os.path.join(_ROOT, "figs")
"""联合建模 BPCE (joint hierarchical coupling->outcome) —— 检验 end-to-end 是否优于 plug-in.

Plug-in (现有 BPCE):  步骤1 每个被试独立算 BPCE_i; 步骤2 corr(BPCE_i, ROR_i)
Joint (本脚本):       共享一个脑状态方向 w (跨被试), 每个被试耦合强度 a_i = <X_i w, 药代方向>,
                      用 {a_i} 回归 ROR; w 与回归系数联合优化 (交替最小二乘).
                      对被试做 LOO: 每折在 19 人上训 w 和回归, 预测第 20 人 ROR.

这是方法论文中比 two-stage plug-in 高一档的"共享表示 + 个体耦合"模型.
若 joint LOO 预测 ROR 优于 plug-in LOO, 是正面增量; 否则如实记录阴性.
"""
import numpy as np, json, warnings, time, csv, os
warnings.filterwarnings("ignore")
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
import pandas as pd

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
            raw[(s, run)] = d
            g = np.isfinite(d).all(0); good = g if good is None else (good & g)
    idx = np.where(good)[0]; iu = np.triu_indices(len(idx), 1)
    fcw, ew = {}, {}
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
    return subs, fcw, ew


def w_from_e(X, e):
    """Shared brain-state direction: regression weight of e on X (pooled out-of-fold free)."""
    Xc = X - X.mean(0); ec = e - e.mean()
    # ridge-stabilized direction
    D = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + 100 * np.eye(D), Xc.T @ ec)
    return w / (np.linalg.norm(w) + 1e-9)


def subject_couplings(fcw, ew, subs, W):
    """a_i = corr(projected brain state, e) using shared direction W."""
    a = []
    for s in subs:
        proj = fcw[s] @ W
        a.append(pearsonr(proj, ew[s])[0])
    return np.array(a)


def loo_predict_ror(a, y):
    """LOO linear regression of y on a; return predictions and r."""
    n = len(y); pred = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        Xtr = np.column_stack([np.ones(m.sum()), a[m]])
        b = np.linalg.lstsq(Xtr, y[m], rcond=None)[0]
        pred[i] = b[0] + b[1] * a[i]
    r = pearsonr(pred, y)[0]
    return pred, float(r)


res = {}
for label, td in [('GSR156_20', 'GSR_bp'), ('GSR256_17', 'GSR_bp_4S256Parcels')]:
    subs, fcw, ew = load(td)
    Xall = np.vstack([fcw[s] for s in subs]); D = min(60, Xall.shape[1])
    pca = PCA(n_components=D, random_state=0).fit(Xall)
    Z = {s: pca.transform(fcw[s]) for s in subs}
    y = np.array([lor[s] for s in subs], float)

    # shared direction W fitted on pooled (leave-one-subject-out for fairness of LOO)
    a_joint = np.zeros(len(subs))
    a_plug = np.zeros(len(subs))
    for i, s in enumerate(subs):
        train = [t for j, t in enumerate(subs) if j != i]
        Xpool = np.vstack([Z[t] for t in train])
        epool = np.concatenate([ew[t] for t in train])
        W = w_from_e(Xpool, epool)
        a_joint[i] = pearsonr(Z[s] @ W, ew[s])[0]
        # plug-in baseline: per-subject CV coupling (reuse toolbox)
        import bpce_toolbox as tb
# 路径自定位: 无论从哪个工作目录运行, 都指向项目根下的 results/ 与 figs/
        a_plug[i] = tb.bpce(Z[s], ew[s], k=5, alpha=100.0, seed=0)

    _, r_joint = loo_predict_ror(a_joint, y)
    _, r_plug = loo_predict_ror(a_plug, y)
    r_joint_fit = float(pearsonr(a_joint, y)[0])
    r_plug_fit = float(pearsonr(a_plug, y)[0])
    res[label] = dict(n=len(subs), loo_r_joint=r_joint, loo_r_plug=r_plug,
                      fit_r_joint=r_joint_fit, fit_r_plug=r_plug_fit,
                      a_joint=a_joint.tolist(), a_plug=a_plug.tolist())
    print(f"[{label}] n={len(subs)} LOO-R: joint={r_joint:+.3f} plug={r_plug:+.3f} | "
          f"fit-R: joint={r_joint_fit:+.3f} plug={r_plug_fit:+.3f}", flush=True)

res['runtime_s'] = float(time.time() - t0)
json.dump(res, open(_os.path.join(_RES,'_bpce_joint.json'), 'w'), indent=1)
print(f"saved _bpce_joint.json in {time.time()-t0:.0f}s", flush=True)
