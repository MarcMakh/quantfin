import pandas as pd
import numpy as np
import itertools
import statsmodels.api as sm

# ── Numba graceful fallback ───────────────────────────────────────────────
try:
    from numba import njit as _njit
    _NUMBA = True
except ImportError:
    def _njit(*a, **k):
        def _w(fn): return fn
        return _w(a[0]) if a and callable(a[0]) else _w
    _NUMBA = False


@_njit
def _kalman_beta(x_arr, y_arr, delta, vt):
    """
    Kalman filter hedge ratio — JIT compiled.
    State: beta_t = beta_{t-1} + noise  (random walk)
    Obs:   y_t    = beta_t * x_t + noise

    Identical recursion to the original Python loop, compiled to C speed.
    """
    n    = len(x_arr)
    betas = np.zeros(n)
    beta  = 0.0
    P     = 1.0
    Q     = delta
    R     = vt
    for t in range(n):
        xt     = x_arr[t]
        yt     = y_arr[t]
        P_pred = P + Q
        S      = xt * P_pred * xt + R
        K      = P_pred * xt / S
        innov  = yt - beta * xt
        beta   = beta + K * innov
        P      = (1.0 - K * xt) * P_pred
        betas[t] = beta
    return betas


@_njit
def _carry_pairs_position(z_arr, raw_arr, corr_arr, stop_z, exit_z, min_corr):
    """
    Stateful position carry-forward for pairs trading — JIT compiled.

    Mirrors the pure-Python fallback in PairsSignalGenerator.generate exactly:
      * enter on a fresh raw signal when flat and correlation holds
      * exit when the correlation regime breaks, on stop-out (|z| > stop_z),
        or when z reverts back through the exit band
      * NaN z-scores record a flat bar without disturbing carried state

    z_arr    : float64 z-score array
    raw_arr  : int8 raw signal array (-1, 0, +1)
    corr_arr : float64 rolling-correlation array (NaN tolerated)
    Returns  : int8 array of carried positions
    """
    n         = len(z_arr)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)

    for i in range(n):
        z    = z_arr[i]
        raw  = raw_arr[i]
        corr = corr_arr[i]

        if z != z:                      # NaN z-score → flat bar, keep state
            positions[i] = np.int8(0)
            continue

        corr_ok = (corr != corr) or (corr >= min_corr)

        if position != np.int8(0) and not corr_ok:
            position = np.int8(0)
        elif abs(z) > stop_z:
            position = np.int8(0)
        elif position == np.int8(1) and z >= -exit_z:
            position = np.int8(0)
        elif position == np.int8(-1) and z <= exit_z:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0) and corr_ok:
            position = raw

        positions[i] = position

    return positions
from statsmodels.tsa.stattools import adfuller
from stat_cache import cached_coint as coint   # shared cache dedupes the Wave A scan
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class PairsTradingParams:

    # --- Pair selection filters ---
    max_pvalue:          float = 0.05    # Engle-Granger cointegration p-value threshold
    min_half_life:       float = 2.0     # Minimum half-life (days) — avoid noise
    max_half_life:       float = 20.0    # Maximum half-life (days) — avoid slow pairs
    max_hurst:           float = 0.45    # Hurst exponent ceiling — must be mean reverting
    min_correlation:     float = 0.70    # Minimum price correlation between pair

    # --- Spread construction ---
    hedge_ratio_window:  int   = 60      # Rolling OLS window for dynamic hedge ratio
    use_rolling_hedge:   bool  = True    # True = dynamic beta, False = fixed full-sample beta

    # --- Z-score ---
    zscore_window:       int   = 30      # Rolling window for z-score normalisation

    # --- Entry / Exit thresholds ---
    entry_z:             float = 2.0     # Open trade when |z| exceeds this
    exit_z:              float = 0.5     # Close trade when |z| returns to this
    stop_z:              float = 3.5     # Stop loss — exit if |z| exceeds this

    # --- Kalman filter hedge ratio ---
    use_kalman:          bool  = False   # Use Kalman filter instead of rolling OLS
    kalman_delta:        float = 1e-4    # Kalman process noise (how fast beta adapts)
    kalman_vt:           float = 1e-3    # Kalman observation noise

    # --- Correlation regime filter ---
    correlation_window:  int   = 60      # Rolling window for correlation check
    min_rolling_corr:    float = 0.60    # Minimum rolling correlation to stay in trade

    # --- Risk ---
    max_pairs_active:    int   = 5       # Maximum concurrent open pairs


# ============================================================
#  HEDGE RATIO ESTIMATOR
# ============================================================

class HedgeRatioEstimator:
    """
    Estimates the hedge ratio (beta) between two assets.

    Two methods:
    1. Rolling OLS  — recalculates beta over a sliding window (adapts to regime changes)
    2. Kalman Filter — continuously updates beta in real time (smoother, faster adaptation)

    The hedge ratio is the number of units of Asset X to hold
    per unit of Asset Y so the spread is stationary.
    spread = Y - beta * X
    """

    def __init__(self, params: PairsTradingParams):
        self.p = params

    # ----------------------------------------------------------
    def rolling_ols(self, y: pd.Series, x: pd.Series) -> pd.Series:
        """
        Rolling OLS beta over a fixed lookback window.
        Re-estimates hedge ratio every day using the last N days.

        Vectorised via closed-form OLS slope:
            beta = cov(Y, X) / var(X)
        This is identical to the statsmodels OLS slope — no loop needed.
        pandas rolling cov/var are Cython-compiled, ~100x faster than
        calling sm.OLS().fit() inside a Python loop.
        """
        window = self.p.hedge_ratio_window
        cov_yx = y.rolling(window).cov(x)
        var_x  = x.rolling(window).var()
        betas  = cov_yx / var_x.replace(0, np.nan)
        betas.name = "beta"
        return betas

    # ----------------------------------------------------------
    def kalman_filter(self, y: pd.Series, x: pd.Series) -> pd.Series:
        """
        Kalman filter hedge ratio.
        Treats beta as a hidden state that evolves over time.
        Adapts faster than rolling OLS to structural breaks.

        State equation:  beta_t = beta_{t-1} + noise (random walk)
        Obs  equation:   y_t    = beta_t * x_t + noise
        """
        delta  = self.p.kalman_delta
        vt     = self.p.kalman_vt

        n      = len(y)
        betas  = np.zeros(n)

        # State and covariance initialisation
        beta   = 0.0
        P      = 1.0           # State covariance
        Q      = delta         # Process noise covariance
        R      = vt            # Observation noise covariance

        x_arr  = x.values
        y_arr  = y.values

        if _NUMBA:
            betas = _kalman_beta(x_arr, y_arr, delta, vt)
        else:
            for t in range(n):
                xt     = x_arr[t]
                yt     = y_arr[t]
                P_pred = P + Q
                S      = xt * P_pred * xt + R
                K      = P_pred * xt / S
                innov  = yt - beta * xt
                beta   = beta + K * innov
                P      = (1 - K * xt) * P_pred
                betas[t] = beta

        return pd.Series(betas, index=y.index, name="beta_kalman")

    # ----------------------------------------------------------
    def estimate(self, y: pd.Series, x: pd.Series) -> pd.Series:
        """Returns hedge ratio series using configured method."""
        if self.p.use_kalman:
            return self.kalman_filter(y, x)
        else:
            return self.rolling_ols(y, x)


# ============================================================
#  SPREAD CONSTRUCTOR
# ============================================================

class PairsSpreadConstructor:
    """
    Builds the spread series from two price series and a hedge ratio.

    spread_t = Y_t - beta_t * X_t

    A stationary spread means the two assets move together
    over the long run — any divergence is expected to revert.
    """

    def __init__(self, params: PairsTradingParams):
        self.p              = params
        self.hedge_estimator = HedgeRatioEstimator(params)

    def build(self, y: pd.Series, x: pd.Series) -> pd.DataFrame:

        beta   = self.hedge_estimator.estimate(y, x)
        spread = y - beta * x

        # Rolling z-score
        window = self.p.zscore_window
        ma     = spread.rolling(window).mean()
        std    = spread.rolling(window).std()
        zscore = (spread - ma) / std

        # Rolling correlation
        corr   = y.rolling(self.p.correlation_window).corr(x)

        df = pd.DataFrame({
            "price_y":  y,
            "price_x":  x,
            "beta":     beta,
            "spread":   spread,
            "spread_ma": ma,
            "spread_std": std,
            "zscore":   zscore,
            "rolling_corr": corr,
        })

        return df


# ============================================================
#  PAIR DIAGNOSTICS
# ============================================================

class PairDiagnostics:
    """
    Full statistical validation of a candidate pair.

    Tests run
    ---------
    1. Engle-Granger cointegration test  — are they cointegrated?
    2. ADF on spread                     — is the spread stationary?
    3. Hurst exponent                    — is it mean reverting?
    4. Half-life                         — how fast does it revert?
    5. Pearson correlation               — do they move together?
    """

    def __init__(self, params: PairsTradingParams):
        self.p = params

    def run(self, y: pd.Series, x: pd.Series) -> dict:

        # 1. Cointegration
        score, coint_pval, _ = coint(y, x)

        # 2. OLS spread + ADF
        x_const  = sm.add_constant(x)
        model    = sm.OLS(y, x_const).fit()
        beta_ols = model.params.iloc[1]
        spread   = y - beta_ols * x

        adf_result = adfuller(spread.dropna())
        adf_pval   = adf_result[1]

        # 3. Hurst
        hurst = self._hurst(spread.dropna())

        # 4. Half-life
        half_life = self._half_life(spread.dropna())

        # 5. Correlation
        correlation = y.corr(x)

        # Filter decision
        passed, reason = self._filter(coint_pval, adf_pval, hurst, half_life, correlation)

        return {
            "beta":          beta_ols,
            "coint_pvalue":  round(coint_pval, 4),
            "adf_pvalue":    round(adf_pval, 4),
            "hurst":         round(hurst, 4),
            "half_life":     round(half_life, 2),
            "correlation":   round(correlation, 4),
            "passed":        passed,
            "reason":        reason,
        }

    # ----------------------------------------------------------
    def _half_life(self, spread: pd.Series) -> float:
        spread_lag = spread.shift(1).dropna()
        spread_ret = (spread - spread.shift(1)).dropna()
        min_len    = min(len(spread_lag), len(spread_ret))
        spread_lag = spread_lag.iloc[:min_len]
        spread_ret = spread_ret.iloc[:min_len]

        x_const = sm.add_constant(spread_lag)
        model   = sm.OLS(spread_ret, x_const).fit()
        phi     = model.params.iloc[1]

        if phi >= 0:
            return np.inf
        return -np.log(2) / phi

    def _hurst(self, series: pd.Series, max_lag: int = 20) -> float:
        arr  = series.values
        lags = range(2, max_lag)
        tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return float(poly[0])

    def _filter(self, coint_pval, adf_pval, hurst, half_life, correlation) -> tuple:
        p = self.p
        if coint_pval > p.max_pvalue:
            return False, f"Cointegration p={coint_pval:.3f} > {p.max_pvalue}"
        if adf_pval > p.max_pvalue:
            return False, f"ADF p={adf_pval:.3f} > {p.max_pvalue}"
        if hurst > p.max_hurst:
            return False, f"Hurst {hurst:.3f} > {p.max_hurst} (trending)"
        if half_life > p.max_half_life:
            return False, f"Half-life {half_life:.1f}d > max {p.max_half_life}d"
        if half_life < p.min_half_life:
            return False, f"Half-life {half_life:.1f}d < min {p.min_half_life}d"
        if correlation < p.min_correlation:
            return False, f"Correlation {correlation:.3f} < {p.min_correlation}"
        return True, "OK"


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class PairsSignalGenerator:
    """
    Generates long/short spread signals from z-score.

    Signal meaning
    --------------
     1  = LONG spread  (buy Y, sell X) — spread too low, expect rise
    -1  = SHORT spread (sell Y, buy X) — spread too high, expect fall
     0  = FLAT

    Correlation filter
    ------------------
    If rolling correlation drops below min_rolling_corr,
    the pair relationship may be breaking down — exit and block new entries.
    """

    def __init__(self, params: PairsTradingParams):
        self.p = params

    def generate(self, spread_df: pd.DataFrame) -> pd.DataFrame:
        p      = self.p
        df     = spread_df.copy()
        df["raw_signal"] = 0

        df.loc[df["zscore"] < -p.entry_z, "raw_signal"] =  1
        df.loc[df["zscore"] >  p.entry_z, "raw_signal"] = -1

        # Carry position — Numba kernel when available
        z_arr    = df["zscore"].values.astype(np.float64)
        raw_arr  = df["raw_signal"].values.astype(np.int8)
        corr_arr = df["rolling_corr"].values.astype(np.float64)

        if _NUMBA:
            df["position"] = _carry_pairs_position(
                z_arr, raw_arr, corr_arr,
                float(p.stop_z), float(p.exit_z), float(p.min_rolling_corr)
            )
        else:
            position  = 0
            positions = []
            for i in range(len(z_arr)):
                z    = z_arr[i]
                raw  = int(raw_arr[i])
                corr = corr_arr[i]
                if z != z:
                    positions.append(0)
                    continue
                corr_ok = (corr != corr) or (corr >= p.min_rolling_corr)
                if position != 0 and not corr_ok:
                    position = 0
                elif abs(z) > p.stop_z:
                    position = 0
                elif position == 1 and z >= -p.exit_z:
                    position = 0
                elif position == -1 and z <= p.exit_z:
                    position = 0
                elif raw != 0 and position == 0 and corr_ok:
                    position = raw
                positions.append(position)
            df["position"] = positions
        return df


# ============================================================
#  PAIRS TRADING STRATEGY — MAIN CLASS
# ============================================================

class PairsTradingStrategy:
    """
    Full pairs trading strategy.

    Pipeline
    --------
    1. Scan all asset combinations
    2. Run diagnostics on each pair (cointegration, ADF, Hurst, half-life, correlation)
    3. Reject pairs that fail filters
    4. Construct spread with dynamic hedge ratio (rolling OLS or Kalman)
    5. Generate z-score signals with correlation regime filter
    6. Return signals ready for BacktestEngine

    Usage
    -----
    strategy = PairsTradingStrategy(prices, params)
    summary  = strategy.scan_all_pairs()         # Rank all pairs
    result   = strategy.run("QQQ", "SP500")      # Single pair pipeline
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[PairsTradingParams] = None):
        self.prices     = prices
        self.params     = params or PairsTradingParams()
        self.diagnostics = PairDiagnostics(self.params)
        self.constructor = PairsSpreadConstructor(self.params)
        self.signal_gen  = PairsSignalGenerator(self.params)

    # ----------------------------------------------------------
    def run(self, asset_y: str, asset_x: str) -> dict:
        """Full pipeline for one pair."""

        y = self.prices[asset_y]
        x = self.prices[asset_x]

        # 1. Diagnostics
        diag = self.diagnostics.run(y, x)

        # 2. Spread construction
        spread_df = self.constructor.build(y, x)

        # 3. Signals (always generate, even if filters failed — for inspection)
        signals = self.signal_gen.generate(spread_df)

        # 4. Blank signals if pair failed filters
        if not diag["passed"]:
            signals["position"] = 0

        return {
            # Pair identity
            "asset_y":       asset_y,
            "asset_x":       asset_x,

            # Diagnostics
            "beta":          diag["beta"],
            "coint_pvalue":  diag["coint_pvalue"],
            "adf_pvalue":    diag["adf_pvalue"],
            "hurst":         diag["hurst"],
            "half_life":     diag["half_life"],
            "correlation":   diag["correlation"],
            "passed_filters": diag["passed"],
            "rejection_reason": diag["reason"],

            # Time series
            "spread":        spread_df["spread"],
            "zscore":        spread_df["zscore"],
            "beta_series":   spread_df["beta"],
            "signals":       signals,
            "position":      signals["position"],
        }

    # ----------------------------------------------------------
    def scan_all_pairs(self) -> pd.DataFrame:
        """
        Scans every combination of assets.
        Returns ranked DataFrame of all pairs with diagnostics and filter results.
        """
        tickers = self.prices.columns.tolist()
        rows    = []

        for asset_y, asset_x in itertools.combinations(tickers, 2):
            result = self.run(asset_y, asset_x)
            rows.append({
                "Asset_Y":         result["asset_y"],
                "Asset_X":         result["asset_x"],
                "Beta":            round(result["beta"], 4),
                "Coint_Pvalue":    result["coint_pvalue"],
                "ADF_Pvalue":      result["adf_pvalue"],
                "Hurst":           result["hurst"],
                "Half_Life":       result["half_life"],
                "Correlation":     result["correlation"],
                "Passed":          result["passed_filters"],
                "Reason":          result["rejection_reason"],
            })

        df = pd.DataFrame(rows)
        df = df.sort_values(["Passed", "Coint_Pvalue"], ascending=[False, True])
        df = df.reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def get_backtest_input(self, asset_y: str, asset_x: str) -> dict:
        """
        Returns a dict formatted for BacktestEngine.run().
        Uses the spread as the price series and position as signal.
        """
        result   = self.run(asset_y, asset_x)
        signals  = result["signals"]

        # BacktestEngine expects signals df with 'position' column
        bt_signals = signals[["zscore", "position"]].copy()
        bt_signals["regime_ok"]   = True
        bt_signals["raw_signal"]  = signals["raw_signal"] if "raw_signal" in signals.columns else 0

        return {
            "asset_y":  asset_y,
            "asset_x":  asset_x,
            "spread":   result["spread"],
            "signals":  bt_signals,
            "passed_filters": result["passed_filters"],
        }
