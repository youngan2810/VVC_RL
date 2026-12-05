"""Bjontegaard Delta rate (BD-rate) computation."""
import warnings

import numpy as np
from scipy.interpolate import interp1d


def _prepare_rate_quality(rate, quality):
    r = np.asarray(rate, float)
    q = np.asarray(quality, float)
    mask = np.isfinite(r) & np.isfinite(q) & (r > 0)
    r, q = r[mask], q[mask]
    if len(r) < 2:
        return None, None, "too_few_points"
    order = np.argsort(r)
    q_sorted = q[order]
    if np.any(np.diff(q_sorted) < -1e-9):
        warnings.warn("BD-rate: quality is non-monotonic in rate",
                      RuntimeWarning, stacklevel=3)
    return r, q, None


def _unique_quality(q, r):
    """Average rates that share the same quality knot."""
    q = np.asarray(q, float)
    r = np.asarray(r, float)
    uq, inv = np.unique(np.round(q, decimals=10), return_inverse=True)
    ur = np.zeros_like(uq)
    for i in range(len(uq)):
        ur[i] = r[inv == i].mean()
    return uq, ur


def bd_rate(rate1, psnr1, rate2, psnr2, warn=True):
    """BD-rate (%) of curve2 vs curve1. Negative = curve2 is better.

    Returns ``np.nan`` when quality ranges do not overlap or either curve has
    fewer than two finite points. Callers must use nan-safe aggregation and
    must not silently mix nan into a mean of valid streams.
    """
    r1, p1, err1 = _prepare_rate_quality(rate1, psnr1)
    r2, p2, err2 = _prepare_rate_quality(rate2, psnr2)
    if r1 is None or r2 is None:
        if warn:
            warnings.warn(f"BD-rate skipped: {err1 or err2}",
                          RuntimeWarning, stacklevel=2)
        return np.nan

    o1, o2 = np.argsort(p1), np.argsort(p2)
    r1, p1, r2, p2 = r1[o1], p1[o1], r2[o2], p2[o2]
    p1, r1 = _unique_quality(p1, r1)
    p2, r2 = _unique_quality(p2, r2)
    if len(p1) < 2 or len(p2) < 2:
        return np.nan

    log_r1, log_r2 = np.log(r1 + 1e-9), np.log(r2 + 1e-9)
    min_p = max(p1.min(), p2.min())
    max_p = min(p1.max(), p2.max())
    if max_p <= min_p:
        if warn:
            warnings.warn(
                f"BD-rate: no quality overlap "
                f"([{p1.min():.4g},{p1.max():.4g}] vs "
                f"[{p2.min():.4g},{p2.max():.4g}])",
                RuntimeWarning, stacklevel=2)
        return np.nan

    samples = np.linspace(min_p, max_p, 100)
    try:
        f1 = interp1d(p1, log_r1, kind="linear", fill_value="extrapolate")
        f2 = interp1d(p2, log_r2, kind="linear", fill_value="extrapolate")
    except Exception as e:
        if warn:
            warnings.warn(f"BD-rate interp failed: {e}",
                          RuntimeWarning, stacklevel=2)
        return np.nan
    avg = (f2(samples) - f1(samples)).mean()
    return float((np.exp(avg) - 1.0) * 100.0)


def bd_psnr(rate1, psnr1, rate2, psnr2):
    """BD-PSNR (dB): quality gain of curve2 vs curve1 at same rate."""
    r1, p1, err1 = _prepare_rate_quality(rate1, psnr1)
    r2, p2, err2 = _prepare_rate_quality(rate2, psnr2)
    if r1 is None or r2 is None:
        return np.nan
    log_r1, log_r2 = np.log(r1 + 1e-9), np.log(r2 + 1e-9)
    o1, o2 = np.argsort(log_r1), np.argsort(log_r2)
    log_r1, p1 = log_r1[o1], p1[o1]
    log_r2, p2 = log_r2[o2], p2[o2]
    min_r = max(log_r1.min(), log_r2.min())
    max_r = min(log_r1.max(), log_r2.max())
    if max_r <= min_r:
        return np.nan
    samples = np.linspace(min_r, max_r, 100)
    f1 = interp1d(log_r1, p1, fill_value="extrapolate")
    f2 = interp1d(log_r2, p2, fill_value="extrapolate")
    return float((f2(samples) - f1(samples)).mean())


def nanmean_sem(values):
    """Nan-safe mean ± SEM; returns (mean, sem, n_valid, n_nan)."""
    v = np.asarray(values, float)
    mask = np.isfinite(v)
    n_valid = int(mask.sum())
    n_nan = int((~mask).sum())
    if n_valid == 0:
        return float("nan"), float("nan"), 0, n_nan
    x = v[mask]
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(n_valid)) if n_valid > 1 else 0.0
    return mean, sem, n_valid, n_nan

