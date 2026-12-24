import pandas as pd
import numpy as np

# ── Numba kernels (graceful fallback if not installed) ────────────────────
try:
    from monte_carlo_engine import _carry_position
    _KERNELS = True
except ImportError:
    _KERNELS = False
import statsmodels.api as sm
from stat_cache import cached_adfuller, memo_stat   # content-keyed, bit-identical
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS — all tuneable inputs in one place
# ============================================================

@dataclass
class MeanReversionParams:

    # --- Spread construction ---
    lookback_window: int = 60          # Rolling window for spread stats (days)

    # --- Entry / exit thresholds ---
    entry_z: float = 2.0               # Z-score level to open a trade
    exit_z: float = 0.0                # Z-score level to close a trade (0 = at mean)
    stop_z: float = 3.5                # Z-score level to stop out (risk limit)

    # --- Filters ---
    max_half_life: float = 20.0        # Reject pairs with half-life > this (days)
    min_half_life: float = 2.0         # Reject pairs with half-life < this (days)
    adf_pvalue_threshold: float = 0.05 # Reject pairs with ADF p-value > this
    hurst_threshold: float = 0.45      # Reject pairs with Hurst exponent > this

    # --- Regime filter ---
    use_regime_filter: bool = True     # Enable/disable regime filter
    trend_ma_window: int = 50          # Moving average window for trend detection
    trend_slope_threshold: float = 0.001  # MA slope above this = trending regime

    # --- Volatility adjustment ---
    use_vol_scaling: bool = True       # Scale position by rolling volatility
    vol_window: int = 20               # Window for spread volatility estimate

    # --- Rolling vs fixed stats ---
    use_rolling_zscore: bool = True    # True = rolling z-score, False = fixed (full-sample)


# ============================================================
#  SPREAD BUILDER
# ============================================================

class SpreadBuilder:
    """
    Constructs the spread between two assets using OLS beta (hedge ratio).
    spread = Y - beta * X
    """

    def __init__(self, prices: pd.DataFrame):
        self.prices = prices

    def build_spread(self, asset_y: str, asset_x: str) -> pd.Series:

        y = self.prices[asset_y]
        x = self.prices[asset_x]

        x_const = sm.add_constant(x)
        model = sm.OLS(y, x_const).fit()
        beta = model.params.iloc[1]

        spread = y - beta * x
        spread.name = f"{asset_y}-{asset_x}_spread"

        return spread, beta


# ============================================================
#  OU PARAMETER ESTIMATOR
# ============================================================

class OUEstimator:
    """
    Estimates Ornstein-Uhlenbeck parameters from a spread series.

    OU process:  dX = κ(μ - X)dt + σ dW

    Parameters
    ----------
    kappa  : mean reversion speed
    mu     : long-run equilibrium
    sigma  : diffusion (volatility)
    """

    @staticmethod
    def estimate(spread: pd.Series) -> dict:

        spread = spread.dropna()
        spread_lag = spread.shift(1).dropna()
        spread_now = spread.iloc[1:]

        x = sm.add_constant(spread_lag)
        model = sm.OLS(spread_now, x).fit()

        a = model.params.iloc[0]   # intercept
        b = model.params.iloc[1]   # AR(1) coefficient

        # Guard: b must be in (0, 1) for mean reversion
        b_clipped = np.clip(b, 1e-6, 1 - 1e-6)

        kappa = -np.log(b_clipped)
        mu = a / (1 - b_clipped)
        sigma = np.std(model.resid)
        half_life = np.log(2) / kappa

        return {
            "kappa": kappa,
            "mu": mu,
            "sigma": sigma,
            "half_life": half_life,
            "ar_coeff": b,
        }


# ============================================================
#  DIAGNOSTIC TESTS
# ============================================================

class SpreadDiagnostics:
    """
    Runs stationarity and mean-reversion diagnostics on a spread.
    """

    @staticmethod
    def adf_test(spread: pd.Series) -> dict:
        result = cached_adfuller(spread.dropna())
        return {
            "adf_statistic": result[0],
            "adf_pvalue": result[1],
            "is_stationary": result[1] < 0.05,
        }

    @staticmethod
    def hurst_exponent(spread: pd.Series, max_lag: int = 20) -> float:
        """
        Estimates Hurst exponent via rescaled range (R/S) method.
        H < 0.5  →  mean reverting
        H = 0.5  →  random walk
        H > 0.5  →  trending
        """
        arr = spread.dropna().values

        def _compute():
            lags = range(2, max_lag)
            tau = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            return poly[0]   # slope = Hurst exponent

        return memo_stat(("hurst_rs", max_lag), arr, _compute)

    @staticmethod
    def variance_ratio_test(spread: pd.Series, k: int = 5) -> dict:
        """
        Simple variance ratio test.
        VR > 1  →  momentum / trending
        VR < 1  →  mean reverting
        VR = 1  →  random walk
        """
        spread = spread.dropna().values
        n = len(spread)
        returns_1 = np.diff(spread)
        returns_k = spread[k:] - spread[:-k]

        var_1 = np.var(returns_1, ddof=1)
        var_k = np.var(returns_k, ddof=1) / k

        vr = var_k / var_1 if var_1 != 0 else np.nan
        return {"variance_ratio": vr, "is_mean_reverting": vr < 1.0}


# ============================================================
#  Z-SCORE ENGINE
# ============================================================

class ZScoreEngine:
    """
    Computes rolling or fixed Z-score for the spread.
    """

    @staticmethod
    def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
        ma = spread.rolling(window).mean()
        std = spread.rolling(window).std()
        return (spread - ma) / std

    @staticmethod
    def fixed_zscore(spread: pd.Series) -> pd.Series:
        return (spread - spread.mean()) / spread.std()


# ============================================================
#  REGIME FILTER
# ============================================================

class RegimeFilter:
    """
    Detects trending regimes where mean reversion is unsafe.
    Returns True if regime is OK to trade (mean-reverting / sideways).
    """

    @staticmethod
    def is_tradeable_regime(
        spread: pd.Series,
        ma_window: int,
        slope_threshold: float
    ) -> pd.Series:

        ma = spread.rolling(ma_window).mean()
        slope = ma.diff()

        # Regime is tradeable when absolute slope is below threshold
        tradeable = slope.abs() < slope_threshold
        return tradeable


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class SignalGenerator:
    """
    Converts Z-score into trade signals with regime and filter gates.

    Signal encoding
    ---------------
     1  = LONG spread  (spread too low, expect rise)
    -1  = SHORT spread (spread too high, expect fall)
     0  = FLAT / no position
    """

    @staticmethod
    def generate(
        zscore: pd.Series,
        regime_mask: pd.Series,
        params: MeanReversionParams,
    ) -> pd.DataFrame:

        signals = pd.DataFrame(index=zscore.index)
        signals["zscore"] = zscore
        signals["regime_ok"] = regime_mask

        signals["raw_signal"] = 0

        # Long signal: spread below -entry_z
        signals.loc[zscore < -params.entry_z, "raw_signal"] = 1

        # Short signal: spread above +entry_z
        signals.loc[zscore > params.entry_z, "raw_signal"] = -1

        # Apply regime filter
        if params.use_regime_filter:
            signals.loc[~signals["regime_ok"], "raw_signal"] = 0

        # Carry position forward — Numba kernel when available
        z_arr   = signals["zscore"].values.astype(np.float64)
        raw_arr = signals["raw_signal"].values.astype(np.int8)

        if _KERNELS:
            signals["position"] = _carry_position(
                raw_arr, z_arr, float(params.stop_z), float(params.exit_z)
            )
        else:
            position  = 0
            positions = []
            for i in range(len(z_arr)):
                z   = z_arr[i]
                raw = int(raw_arr[i])
                if z != z:
                    positions.append(0)
                    continue
                if abs(z) > params.stop_z:
                    position = 0
                elif position == 1 and z >= -params.exit_z:
                    position = 0
                elif position == -1 and z <= params.exit_z:
                    position = 0
                elif raw != 0 and position == 0:
                    position = raw
                positions.append(position)
            signals["position"] = positions
        return signals


# ============================================================
#  MEAN REVERSION STRATEGY — MAIN CLASS
# ============================================================

class MeanReversionStrategy:
    """
    Full OU-based mean reversion strategy for a single asset pair.

    Usage
    -----
    strategy = MeanReversionStrategy(prices, params)
    result   = strategy.run(asset_y="AAPL", asset_x="QQQ")
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[MeanReversionParams] = None):
        self.prices = prices
        self.params = params or MeanReversionParams()

        self.spread_builder  = SpreadBuilder(prices)
        self.ou_estimator    = OUEstimator()
        self.diagnostics     = SpreadDiagnostics()
        self.zscore_engine   = ZScoreEngine()
        self.regime_filter   = RegimeFilter()
        self.signal_gen      = SignalGenerator()

    # ----------------------------------------------------------
    def run(self, asset_y: str, asset_x: str) -> dict:
        """
        Full pipeline for one pair.
        Returns a result dict with: params, diagnostics, signals dataframe.
        """

        p = self.params

        # 1. Build spread
        spread, beta = self.spread_builder.build_spread(asset_y, asset_x)

        # 2. OU estimation
        ou = self.ou_estimator.estimate(spread)

        # 3. Diagnostics
        adf    = self.diagnostics.adf_test(spread)
        hurst  = self.diagnostics.hurst_exponent(spread)
        vr     = self.diagnostics.variance_ratio_test(spread)

        # 4. Filter checks — log reasons for rejection
        passed, rejection_reason = self._apply_filters(ou, adf, hurst)

        # 5. Z-score
        if p.use_rolling_zscore:
            zscore = self.zscore_engine.rolling_zscore(spread, p.lookback_window)
        else:
            zscore = self.zscore_engine.fixed_zscore(spread)

        # 6. Regime filter
        regime_mask = self.regime_filter.is_tradeable_regime(
            spread, p.trend_ma_window, p.trend_slope_threshold
        )

        # 7. Signals (only if pair passed all filters)
        if passed:
            signals_df = self.signal_gen.generate(zscore, regime_mask, p)
        else:
            signals_df = pd.DataFrame(index=spread.index,
                                      columns=["zscore", "regime_ok", "raw_signal", "position"])
            signals_df[:] = np.nan
            signals_df["position"] = 0

        return {
            # Pair info
            "asset_y":          asset_y,
            "asset_x":          asset_x,
            "beta":             beta,

            # OU parameters
            "kappa":            ou["kappa"],
            "mu":               ou["mu"],
            "sigma":            ou["sigma"],
            "half_life":        ou["half_life"],

            # Diagnostics
            "adf_pvalue":       adf["adf_pvalue"],
            "is_stationary":    adf["is_stationary"],
            "hurst":            hurst,
            "variance_ratio":   vr["variance_ratio"],

            # Filter result
            "passed_filters":   passed,
            "rejection_reason": rejection_reason,

            # Time series
            "spread":           spread,
            "zscore":           signals_df["zscore"],
            "position":         signals_df["position"],
            "signals":          signals_df,
        }

    # ----------------------------------------------------------
    def scan_all_pairs(self) -> pd.DataFrame:
        """
        Runs the strategy across every combination of assets in prices.
        Returns a summary DataFrame sorted by tradability.
        """
        import itertools
        tickers = self.prices.columns.tolist()
        rows = []

        for asset_y, asset_x in itertools.combinations(tickers, 2):
            result = self.run(asset_y, asset_x)
            rows.append({
                "Asset_Y":          result["asset_y"],
                "Asset_X":          result["asset_x"],
                "Beta":             result["beta"],
                "Half_Life":        round(result["half_life"], 2),
                "Kappa":            round(result["kappa"], 4),
                "Sigma":            round(result["sigma"], 4),
                "ADF_pvalue":       round(result["adf_pvalue"], 4),
                "Hurst":            round(result["hurst"], 4),
                "Variance_Ratio":   round(result["variance_ratio"], 4),
                "Passed_Filters":   result["passed_filters"],
                "Rejection_Reason": result["rejection_reason"],
            })

        df = pd.DataFrame(rows)
        df = df.sort_values(["Passed_Filters", "ADF_pvalue"], ascending=[False, True])
        df = df.reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def _apply_filters(self, ou: dict, adf: dict, hurst: float) -> tuple[bool, str]:

        p = self.params

        if adf["adf_pvalue"] > p.adf_pvalue_threshold:
            return False, f"ADF p={adf['adf_pvalue']:.3f} > {p.adf_pvalue_threshold}"

        if ou["half_life"] > p.max_half_life:
            return False, f"Half-life {ou['half_life']:.1f}d > max {p.max_half_life}d"

        if ou["half_life"] < p.min_half_life:
            return False, f"Half-life {ou['half_life']:.1f}d < min {p.min_half_life}d"

        if hurst > p.hurst_threshold:
            return False, f"Hurst {hurst:.3f} > {p.hurst_threshold} (trending)"

        return True, "OK"
