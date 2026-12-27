# -*- coding: utf-8 -*-
"""BPCE: cross-validated brain-pharmacokinetic coupling estimator.

For one subject, X has shape (T, D) (windowed brain-state features) and e has
shape (T,) (effect-site drug concentration for the same windows). BPCE is the
Pearson correlation between e and the out-of-fold Ridge prediction of e from X:

    BPCE(X, e) = corr(e, e_hat_oof)

Cross-fitting removes the in-sample dimension-inflation term sqrt(D/T) that
affects ordinary correlation when D approaches or exceeds T. Automatic
autocorrelation is not removed by random KFold; use leakage_audit.py to check
how much of the absolute coupling comes from shared slow trends.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, TimeSeriesSplit
from scipy.stats import pearsonr, spearmanr

__all__ = [
    "bpce", "cv_coupling", "tonic_phasic", "circular_shift_null",
    "gc_coupling", "full_report", "lowpass", "hill_func", "simulate_pair",
]

# ---------------------------------------------------------------------------
# 1. Core estimator
# ---------------------------------------------------------------------------

def _as2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return X


def cv_coupling(X, e, k=5, alpha=100.0, cv="kfold", seed=0,
                return_pred=False):
    """Cross-validated brain->pharmacokinetics predictability.

    Parameters
    ----------
    X : (T, D) array
    e : (T,) array
    k : number of folds
    alpha : Ridge regularization (fixed, common to all subjects)
    cv : 'kfold' (shuffled) or 'timeseries' (expanding window, leak-free)
    seed : fold seed (fixed for reproducibility)
    return_pred : also return the out-of-fold predictions

    Returns
    -------
    rho : float in [-1, 1], cross-validated Pearson correlation
    (pred) : out-of-fold predictions if return_pred
    """
    X = _as2d(X)
    e = np.asarray(e, dtype=float).ravel()
    T = len(e)
    assert X.shape[0] == T, "X and e must have the same length"
    pred = np.full(T, np.nan)

    if cv == "kfold":
        splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
        folds = list(splitter.split(X))
    elif cv == "timeseries":
        splitter = TimeSeriesSplit(n_splits=k)
        folds = list(splitter.split(X))
    else:
        raise ValueError("cv must be 'kfold' or 'timeseries'")

    for tr, te in folds:
        if len(tr) < 5 or len(te) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])
        m = Ridge(alpha=alpha).fit(Xtr, e[tr])
        pred[te] = m.predict(Xte)

    ok = np.isfinite(pred)
    if ok.sum() < 5 or np.std(pred[ok]) < 1e-12 or np.std(e[ok]) < 1e-12:
        rho = 0.0
    else:
        rho = float(pearsonr(pred[ok], e[ok])[0])
    if return_pred:
        return rho, pred
    return rho


def bpce(X, e, **kwargs):
    """Alias of cv_coupling with the canonical default (5-fold shuffled Ridge)."""
    return cv_coupling(X, e, k=kwargs.pop("k", 5),
                       alpha=kwargs.pop("alpha", 100.0),
                       cv=kwargs.pop("cv", "kfold"),
                       seed=kwargs.pop("seed", 0), **kwargs)


# ---------------------------------------------------------------------------
# 2. Tonic / phasic decomposition
# ---------------------------------------------------------------------------

def lowpass(v, win=21):
    """Centered moving-average low-pass with edge padding (no phase shift)."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v[:, None]
        squeeze = True
    else:
        squeeze = False
    pad = win // 2
    vp = np.pad(v, ((pad, pad), (0, 0)), mode="edge")
    cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(vp, axis=0)])
    out = (cs[win:] - cs[:-win]) / win
    return out[:, 0] if squeeze else out


def tonic_phasic(X, e, smooth_win=21, k=5, alpha=100.0, cv="kfold", seed=0):
    """Decompose BPCE into slow (tonic) and fast (phasic) coupling.

    Note: the low-pass split is not reliable for within-subject inference
    at this time scale.  After
    smoothing, samples become strongly autocorrelated, so shuffled K-fold
    leaks neighbouring windows into training (tonic ~= 0.98 even when the
    true coupling is ZERO); blocked CV with a gap over-corrects (~= -0.7).
    Effective sample size after 21-window smoothing is ~10, far below D.

    Tonic/phasic values are usable for between-subject ranking only,
    not as absolute within-subject coupling.
    The primary estimator must be `bpce()` on the zero-lag raw signals,
    with `circular_shift_null()` for the time-locking control.

    Returns dict with:
        bpce      : raw zero-lag coupling on the unfiltered signals
        tonic     : coupling between low-pass components
        phasic    : coupling between high-pass residuals
        tonic_var : fraction of e variance in the slow band
        phasic_var: fraction of e variance in the fast band
    """
    X = _as2d(X)
    e = np.asarray(e, dtype=float).ravel()
    Xs = lowpass(X, smooth_win)
    es = lowpass(e, smooth_win)
    Xr = X - Xs
    er = e - es

    kw = dict(k=k, alpha=alpha, cv=cv, seed=seed)
    raw = cv_coupling(X, e, **kw)
    ton = cv_coupling(Xs, es, **kw)
    pha = cv_coupling(Xr, er, **kw)

    ve = np.var(e)
    return {
        "bpce": float(raw),
        "tonic": float(ton),
        "phasic": float(pha),
        "tonic_var": float(np.var(es) / ve) if ve > 0 else 0.0,
        "phasic_var": float(np.var(er) / ve) if ve > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Circular-shift null (time-alignment control)
# ---------------------------------------------------------------------------

def circular_shift_null(X, e, shifts=None, k=5, alpha=100.0, seed=0):
    """Coupling after circularly shifting e relative to X.

    A genuine time-locked coupling should decay with shift; a coupling driven
    only by a shared slow trend stays high for all shifts.
    """
    X = _as2d(X)
    e = np.asarray(e, dtype=float).ravel()
    T = len(e)
    if shifts is None:
        shifts = [int(round(f * T)) for f in (0.0, 0.1, 0.2, 0.3, 0.5)]
    out = {}
    for s in shifts:
        es = np.roll(e, s)
        out[int(s)] = float(cv_coupling(X, es, k=k, alpha=alpha,
                                        cv="kfold", seed=seed))
    return out


# ---------------------------------------------------------------------------
# 4. Cross-band coupling (information-flow style, for ablation)
# ---------------------------------------------------------------------------

def gc_coupling(X, e, lag=1, k=5, alpha=100.0, seed=0):
    """Lagged coupling: predict e[t] from X[t-lag] (tests directionality)."""
    X = _as2d(X)
    e = np.asarray(e, dtype=float).ravel()
    if lag <= 0:
        return cv_coupling(X, e, k=k, alpha=alpha, seed=seed)
    Xl, el = X[:-lag], e[lag:]
    return cv_coupling(Xl, el, k=k, alpha=alpha, seed=seed)


def full_report(X, e, smooth_win=21, k=5, alpha=100.0, seed=0,
                with_shift=True):
    """One-call report of all coupling quantities for a single subject."""
    rep = tonic_phasic(X, e, smooth_win=smooth_win, k=k, alpha=alpha, seed=seed)
    rep["lag1"] = float(gc_coupling(X, e, lag=1, k=k, alpha=alpha, seed=seed))
    rep["lag3"] = float(gc_coupling(X, e, lag=3, k=k, alpha=alpha, seed=seed))
    if with_shift:
        cs = circular_shift_null(X, e, k=k, alpha=alpha, seed=seed)
        rep["shift_curve"] = cs
        lags = sorted(cs)
        rep["shift_drop"] = float(cs[lags[0]] - np.mean([cs[s] for s in lags[1:]]))
    return rep


# ---------------------------------------------------------------------------
# 5. Synthetic data generator (for simulation study / method validation)
# ---------------------------------------------------------------------------

def hill_func(t, C50=1.5, n=4.0, Emax=1.0, E0=0.0):
    """Hill / sigmoid concentration-effect curve."""
    t = np.asarray(t, dtype=float)
    return E0 + (Emax - E0) * (t ** n) / (C50 ** n + t ** n)


def simulate_pair(T=200, D=60, coupling=0.6, phasic_frac=0.3,
                  snr=1.0, seed=0, nonlinear=False, drift=0.0):
    """Generate X, e with a KNOWN coupling strength for method validation.

    e = slow pharmacokinetic curve + fast fluctuation
    X = coupling * hill(e) projected into D dims + noise + slow drift
    true tonic coupling  ~ coupling * (1 - phasic_frac)
    true phasic coupling ~ coupling * phasic_frac

    Returns X (T,D), e (T), truth dict.
    """
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, T)
    # pharmacokinetic envelope: ramp up then plateau then washout
    e_slow = hill_func(np.clip(t * 3, 0, 3), C50=1.0) - 0.3 * hill_func(np.clip((t - 0.7) * 5, 0, 3), C50=1.0)
    e_slow = (e_slow - e_slow.mean()) / (e_slow.std() + 1e-9)
    e_fast = rng.randn(T)
    e = (1 - phasic_frac) * e_slow + phasic_frac * e_fast

    # brain latent driven by drug with known coupling
    w = rng.randn(D); w /= np.linalg.norm(w)
    if nonlinear:
        drive = np.tanh(hill_func(np.abs(e), C50=0.8))
    else:
        drive = e
    latent = coupling * np.outer(drive, w)
    # independent slow drift (nuisance shared trend)
    wd = rng.randn(D); wd /= np.linalg.norm(wd)
    drift_ts = np.sin(2 * np.pi * t * (1 + 0.3 * rng.rand()))
    latent += drift * np.outer(drift_ts, wd)
    X = latent + snr * rng.randn(T, D)

    truth = {
        "coupling": float(coupling),
        "tonic_true": float(coupling * (1 - phasic_frac)),
        "phasic_true": float(coupling * phasic_frac),
        "snr": float(snr),
        "drift": float(drift),
        "nonlinear": bool(nonlinear),
    }
    return X, e, truth


if __name__ == "__main__":
    # quick smoke test
    X, e, truth = simulate_pair(seed=1)
    print("truth:", truth)
    print("report:", full_report(X, e))
