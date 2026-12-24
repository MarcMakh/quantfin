"""
stat_cache.py
=============
Shared, content-keyed cache for expensive statistical tests.

Within a single pipeline run the Engle-Granger cointegration test is computed on
the *same* (series_a, series_b) inputs by more than one module — the dedicated
CointegrationScanner (Wave A) and the PairsTradingStrategy diagnostics (Wave B)
both scan every C(n,2) pair of the identical price frame in the same order.
Each coint() call runs an OLS plus an ADF internally, so the second full scan is
pure duplicated work.

The same applies to the single-series diagnostics (ADF, Hurst): the winning
pair is re-run after every scan, the execution layer re-runs it again, and the
walk-forward grid search feeds the identical slice through every parameter
combination. cached_adfuller / memo_stat collapse all of those repeats.

Memoising on the byte content of the inputs collapses duplicates to a single
computation. The returned values are exactly what the underlying functions
would return — bit-identical, since they are deterministic for a given input.
"""

import hashlib
import numpy as np
from statsmodels.tsa.stattools import coint as _sm_coint
from statsmodels.tsa.stattools import adfuller as _sm_adfuller

_COINT_CACHE: dict = {}
_COINT_CACHE_MAX = 8192


def _as_array(series) -> np.ndarray:
    try:
        return series.to_numpy(dtype=float)
    except AttributeError:
        return np.asarray(series, dtype=float)


def _key(a: np.ndarray, b: np.ndarray) -> bytes:
    # Order matters: coint(a, b) != coint(b, a). Hash each side separately
    # and concatenate so the key encodes both content and direction.
    ha = hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=16).digest()
    hb = hashlib.blake2b(np.ascontiguousarray(b).tobytes(), digest_size=16).digest()
    return ha + hb


def cached_coint(series_a, series_b):
    """
    Memoised statsmodels.tsa.stattools.coint.

    Returns the same (score, pvalue, crit_values) tuple. Callers discard the
    crit_values, so sharing the cached tuple is safe (no mutation).
    """
    key = _key(_as_array(series_a), _as_array(series_b))
    hit = _COINT_CACHE.get(key)
    if hit is not None:
        return hit

    val = _sm_coint(series_a, series_b)

    if len(_COINT_CACHE) >= _COINT_CACHE_MAX:
        for k in list(_COINT_CACHE.keys())[: _COINT_CACHE_MAX // 8]:
            _COINT_CACHE.pop(k, None)
    _COINT_CACHE[key] = val
    return val


# ── Single-series statistics ───────────────────────────────────────────────

_STAT_CACHE: dict = {}
_STAT_CACHE_MAX = 8192


def memo_stat(kind, series, compute):
    """
    Content-keyed memo for a deterministic statistic of one series.

    `kind` must uniquely identify the computation (name + any parameters that
    change the result), since different modules use different estimators for
    the same statistic (e.g. two Hurst implementations). The cached value is
    bit-identical to recomputation.
    """
    arr = _as_array(series)
    key = (kind, hashlib.blake2b(
        np.ascontiguousarray(arr).tobytes(), digest_size=16).digest())
    hit = _STAT_CACHE.get(key)
    if hit is not None:
        return hit

    val = compute()

    if len(_STAT_CACHE) >= _STAT_CACHE_MAX:
        for k in list(_STAT_CACHE.keys())[: _STAT_CACHE_MAX // 8]:
            _STAT_CACHE.pop(k, None)
    _STAT_CACHE[key] = val
    return val


def cached_adfuller(series, **kwargs):
    """
    Memoised statsmodels.tsa.stattools.adfuller.

    Returns the same result tuple. adfuller's AIC auto-lag runs ~16 internal
    regressions per call, which makes it the dominant cost of every pair scan
    — and the winning pair is re-tested on identical bytes several times per
    pipeline run. Callers only read the tuple, so sharing it is safe.
    """
    kind = ("adfuller", tuple(sorted(kwargs.items())))
    return memo_stat(kind, series, lambda: _sm_adfuller(series, **kwargs))
