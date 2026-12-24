import pandas as pd
import numpy as np

# ── Numba graceful fallback ───────────────────────────────────────────────
try:
    from numba import njit as _njit
    _NUMBA = True
except ImportError:
    def _njit(*a, **k):
        def _w(fn): return fn
        return _w(a[0]) if a and callable(a[0]) else _w
    _NUMBA = False

# Import compiled kernels from Monte Carlo module if available
try:
    from monte_carlo_engine import _ewma_vol_core, _carry_vol_position
    _KERNELS = True
except ImportError:
    _KERNELS = False
from dataclasses import dataclass
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class VolatilityParams:

    # --- Realised volatility ---
    rv_short_window:    int   = 10      # Short-term realised vol window (days)
    rv_medium_window:   int   = 21      # Medium-term realised vol window (1 month)
    rv_long_window:     int   = 63      # Long-term realised vol window (3 months)
    annualise_factor:   int   = 252     # Trading days per year

    # --- Volatility ratio (VR) ---
    # VR = short-term vol / long-term vol
    # VR > 1 → vol expanding  (spike regime)
    # VR < 1 → vol compressing (crush regime)
    vr_spike_threshold:   float = 1.20  # VR above this = vol spike signal
    vr_crush_threshold:   float = 0.80  # VR below this = vol crush signal

    # --- Volatility of volatility (VoV) ---
    vov_window:         int   = 21      # Window for vol-of-vol calculation
    vov_threshold:      float = 0.30    # High VoV = unstable vol regime

    # --- Bollinger Bands on volatility ---
    bb_window:          int   = 20      # Bollinger band window applied to vol series
    bb_std:             float = 2.0     # Band width in standard deviations

    # --- GARCH-style vol forecast (simplified EWMA) ---
    ewma_lambda:        float = 0.94    # RiskMetrics decay factor (0.94 = daily standard)

    # --- ATR regime ---
    atr_window:         int   = 14      # ATR window
    atr_expansion_mult: float = 1.50    # ATR above this multiple of its MA = expanding

    # --- Skewness / kurtosis filter ---
    skew_window:        int   = 60      # Rolling window for return skewness
    kurt_window:        int   = 60      # Rolling window for return kurtosis
    high_kurt_threshold: float = 3.0    # Excess kurtosis above this = fat tails present

    # --- Signal thresholds ---
    entry_vol_pct:      float = 0.20    # Annualised vol above this = high vol regime
    low_vol_pct:        float = 0.10    # Annualised vol below this = low vol regime
    vol_trend_window:   int   = 10      # Window to detect vol rising vs falling

    # --- Strategy modes ---
    # "long_vol"  : profit from vol spikes (buy when vol is low, sell when it spikes)
    # "short_vol" : profit from vol crush  (sell when vol is high, buy when it reverts)
    # "adaptive"  : switch between modes based on vol regime
    mode:               str   = "adaptive"


# ============================================================
#  VOLATILITY INDICATORS
# ============================================================

class VolatilityIndicators:
    """
    Computes the full suite of volatility indicators from a price series.

    Indicators
    ----------
    Realised Vol    : Rolling standard deviation of returns (3 timeframes)
    Vol Ratio       : Short vol / long vol — detects expansion vs compression
    Vol of Vol      : Std dev of rolling vol — measures vol regime instability
    EWMA Vol        : Exponentially weighted vol forecast (RiskMetrics model)
    Bollinger Bands : Applied to the vol series itself — detects extreme vol levels
    ATR             : Average True Range — raw price range as vol proxy
    Return Skew     : Rolling skewness — asymmetry in return distribution
    Return Kurt     : Rolling kurtosis — fat tails / crash risk indicator
    Vol Trend       : Whether vol is rising or falling (momentum of vol)
    """

    def __init__(self, params: VolatilityParams):
        self.p = params

    def compute_all(self, prices: pd.Series) -> pd.DataFrame:

        df = pd.DataFrame(index=prices.index)
        df["price"]   = prices
        df["returns"] = prices.pct_change()

        df = self._realised_vol(df)
        df = self._vol_ratio(df)
        df = self._vov(df)
        df = self._ewma_vol(df)
        df = self._bollinger_on_vol(df)
        df = self._atr(df)
        df = self._skew_kurt(df)
        df = self._vol_trend(df)
        df = self._vol_regime(df)

        return df

    # ----------------------------------------------------------
    def _realised_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rolling standard deviation of log returns, annualised.
        Three timeframes capture short bursts, medium cycles, long baseline.
        """
        p    = self.p
        logs = np.log(df["price"] / df["price"].shift(1))
        scale = np.sqrt(p.annualise_factor)

        df["rv_short"]  = logs.rolling(p.rv_short_window).std()  * scale
        df["rv_medium"] = logs.rolling(p.rv_medium_window).std() * scale
        df["rv_long"]   = logs.rolling(p.rv_long_window).std()   * scale
        return df

    # ----------------------------------------------------------
    def _vol_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Vol Ratio = short-term vol / long-term vol.
        VR > 1  → vol expanding (recent moves larger than historical)
        VR < 1  → vol compressing (recent moves smaller than historical)
        Spikes in VR often precede trend reversals or momentum breakouts.
        """
        p = self.p
        df["vol_ratio"] = df["rv_short"] / df["rv_long"].replace(0, np.nan)

        df["vol_spike"] = df["vol_ratio"] > p.vr_spike_threshold
        df["vol_crush"] = df["vol_ratio"] < p.vr_crush_threshold
        return df

    # ----------------------------------------------------------
    def _vov(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volatility of Volatility.
        Measures how unstable the vol regime itself is.
        High VoV = erratic vol → wider position sizing, caution.
        Low VoV  = stable vol  → more reliable signals.
        """
        p = self.p
        df["vov"] = df["rv_medium"].rolling(p.vov_window).std()
        df["high_vov"] = df["vov"] > p.vov_threshold
        return df

    # ----------------------------------------------------------
    def _ewma_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        EWMA volatility forecast (RiskMetrics model).
        sigma_t^2 = lambda * sigma_{t-1}^2 + (1-lambda) * r_{t-1}^2
        More weight on recent returns than rolling window.
        lambda = 0.94 is the standard daily RiskMetrics parameter.
        """
        p       = self.p
        lam     = p.ewma_lambda
        returns = df["returns"].fillna(0).values
        n       = len(returns)
        ewma    = np.zeros(n)

        if n > 0:
            ewma[0] = returns[0] ** 2

        if _KERNELS:
            df["ewma_vol"] = _ewma_vol_core(returns, lam, p.annualise_factor)
        else:
            for t in range(1, n):
                ewma[t] = lam * ewma[t - 1] + (1 - lam) * returns[t - 1] ** 2
            df["ewma_vol"] = np.sqrt(ewma) * np.sqrt(p.annualise_factor)
        return df

    # ----------------------------------------------------------
    def _bollinger_on_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Bollinger Bands applied to the volatility series (not price).
        Upper band hit → vol extremely elevated → expect reversion (short vol)
        Lower band hit → vol extremely suppressed → expect spike (long vol)
        """
        p  = self.p
        ma = df["rv_medium"].rolling(p.bb_window).mean()
        sd = df["rv_medium"].rolling(p.bb_window).std()

        df["vol_bb_upper"] = ma + p.bb_std * sd
        df["vol_bb_lower"] = ma - p.bb_std * sd
        df["vol_bb_mid"]   = ma

        df["vol_above_upper"] = df["rv_medium"] > df["vol_bb_upper"]
        df["vol_below_lower"] = df["rv_medium"] < df["vol_bb_lower"]
        return df

    # ----------------------------------------------------------
    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ATR as a raw price-range based vol proxy.
        ATR expansion (current ATR >> ATR MA) signals regime shift.
        """
        p    = self.p
        high = df["price"].rolling(2).max()
        low  = df["price"].rolling(2).min()
        tr   = high - low

        df["atr"]        = tr.rolling(p.atr_window).mean()
        df["atr_ma"]     = df["atr"].rolling(p.atr_window * 2).mean()
        df["atr_expand"] = df["atr"] > df["atr_ma"] * p.atr_expansion_mult
        return df

    # ----------------------------------------------------------
    def _skew_kurt(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rolling skewness and kurtosis of returns.
        Skew < 0 → negative tail risk (crash risk)
        High kurtosis → fat tails → more extreme moves likely
        Used as a risk overlay — wide position sizing when tails are fat.
        """
        p = self.p
        df["skewness"] = df["returns"].rolling(p.skew_window).skew()
        df["kurtosis"] = df["returns"].rolling(p.kurt_window).kurt()
        df["fat_tails"] = df["kurtosis"] > p.high_kurt_threshold
        return df

    # ----------------------------------------------------------
    def _vol_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detects whether volatility is rising or falling.
        vol_trend =  1 → vol increasing (expanding regime)
        vol_trend = -1 → vol decreasing (compressing regime)
        """
        p = self.p
        df["vol_trend"] = np.where(
            df["rv_medium"] > df["rv_medium"].shift(p.vol_trend_window), 1, -1
        )
        return df

    # ----------------------------------------------------------
    def _vol_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classifies the current vol environment into one of four regimes:
        'high_expanding'  → highest risk, momentum strategies preferred
        'high_compressing'→ vol spike fading, short vol opportunity
        'low_expanding'   → vol building, prepare for breakout
        'low_stable'      → mean reversion / pairs trading preferred
        """
        p = self.p

        conditions = [
            (df["rv_medium"] >= p.entry_vol_pct) & (df["vol_trend"] == 1),
            (df["rv_medium"] >= p.entry_vol_pct) & (df["vol_trend"] == -1),
            (df["rv_medium"] <  p.entry_vol_pct) & (df["vol_trend"] == 1),
            (df["rv_medium"] <  p.entry_vol_pct) & (df["vol_trend"] == -1),
        ]
        labels = ["high_expanding", "high_compressing", "low_expanding", "low_stable"]

        df["vol_regime"] = np.select(conditions, labels, default="unknown")
        return df


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class VolatilitySignalGenerator:
    """
    Generates trading signals based on volatility regime.

    Three modes
    -----------
    long_vol  : Buy when vol is low and compressing, sell when it spikes
                → profits from vol expansion events

    short_vol : Sell (short) when vol is extremely elevated, buy back when it reverts
                → profits from vol mean reversion after spikes

    adaptive  : Switches between long_vol and short_vol based on current regime
                → long_vol in low_stable/low_expanding
                → short_vol in high_compressing

    Signal encoding
    ---------------
     1 = long  position (long vol or short vol entry depending on mode)
    -1 = short position
     0 = flat
    """

    def __init__(self, params: VolatilityParams):
        self.p = params

    def generate(self, indicators: pd.DataFrame) -> pd.DataFrame:
        p   = self.p
        df  = indicators.copy()
        df["raw_signal"] = 0

        if p.mode == "long_vol":
            df = self._long_vol_signals(df)
        elif p.mode == "short_vol":
            df = self._short_vol_signals(df)
        else:  # adaptive
            df = self._adaptive_signals(df)

        # Carry position forward — Numba kernel when available
        raw_arr      = df["raw_signal"].values.astype(np.int8)
        regime_arr   = df["vol_regime"].values
        high_arr     = np.array(
            [r in ("high_expanding", "high_compressing") for r in regime_arr],
            dtype=np.bool_
        )

        if _KERNELS:
            df["position"] = _carry_vol_position(raw_arr, high_arr)
        else:
            position  = 0
            positions = []
            for i in range(len(df)):
                raw  = int(raw_arr[i])
                high = bool(high_arr[i])
                if position == 1 and high:
                    position = 0
                elif position == -1 and not high:
                    position = 0
                elif raw != 0 and position == 0:
                    position = raw
                positions.append(position)
            df["position"] = positions
        return df

    # ----------------------------------------------------------
    def _long_vol_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enter LONG when vol is suppressed (below lower Bollinger Band on vol).
        Rationale: vol mean-reverts — extremely low vol precedes spikes.
        """
        df.loc[df["vol_below_lower"] & (df["vol_trend"] == -1), "raw_signal"] = 1
        return df

    def _short_vol_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enter SHORT when vol is extremely elevated (above upper BB on vol)
        and beginning to compress.
        Rationale: vol spikes are transient — elevated vol tends to revert.
        """
        df.loc[
            df["vol_above_upper"] & (df["vol_trend"] == -1), "raw_signal"
        ] = -1
        return df

    def _adaptive_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adaptive mode — selects signal type based on vol regime.
        """
        # Long vol: enter when vol is low and stable
        df.loc[
            df["vol_below_lower"] & (df["vol_regime"] == "low_stable"),
            "raw_signal"
        ] = 1

        # Short vol: enter when vol is high and starting to compress
        df.loc[
            df["vol_above_upper"] & (df["vol_regime"] == "high_compressing"),
            "raw_signal"
        ] = -1

        return df


# ============================================================
#  VOLATILITY STRATEGY — MAIN CLASS
# ============================================================

class VolatilityStrategy:
    """
    Full volatility strategy — single asset and cross-asset vol surface.

    Usage
    -----
    strategy = VolatilityStrategy(prices, params)
    result   = strategy.run("AAPL")
    summary  = strategy.run_all()
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[VolatilityParams] = None):
        self.prices     = prices
        self.params     = params or VolatilityParams()
        self.indicators = VolatilityIndicators(self.params)
        self.signal_gen = VolatilitySignalGenerator(self.params)

    # ----------------------------------------------------------
    def run(self, ticker: str) -> dict:
        """Full pipeline for one asset."""

        prices     = self.prices[ticker]
        ind        = self.indicators.compute_all(prices)
        signals    = self.signal_gen.generate(ind)

        latest = signals.dropna(subset=["rv_medium"]).iloc[-1] \
                 if not signals.dropna(subset=["rv_medium"]).empty else None

        return {
            "ticker":          ticker,
            "indicators":      ind,
            "signals":         signals,
            "position":        signals["position"],

            # Latest snapshot
            "latest_position": int(latest["position"])         if latest is not None else 0,
            "latest_rv_short": round(latest["rv_short"],  4)   if latest is not None else None,
            "latest_rv_med":   round(latest["rv_medium"], 4)   if latest is not None else None,
            "latest_rv_long":  round(latest["rv_long"],   4)   if latest is not None else None,
            "latest_vol_ratio":round(latest["vol_ratio"], 4)   if latest is not None else None,
            "latest_ewma_vol": round(latest["ewma_vol"],  4)   if latest is not None else None,
            "latest_regime":   latest["vol_regime"]            if latest is not None else None,
            "latest_skew":     round(latest["skewness"],  4)   if latest is not None else None,
            "latest_kurt":     round(latest["kurtosis"],  4)   if latest is not None else None,
        }

    # ----------------------------------------------------------
    def run_all(self) -> pd.DataFrame:
        """
        Runs volatility strategy on all tickers.
        Returns a summary table useful for portfolio-level vol monitoring.
        """
        rows = []
        for ticker in self.prices.columns:
            result = self.run(ticker)
            rows.append({
                "Ticker":        ticker,
                "Signal":        result["latest_position"],
                "Vol_Regime":    result["latest_regime"],
                "RV_Short_%":    round((result["latest_rv_short"] or 0) * 100, 2),
                "RV_Med_%":      round((result["latest_rv_med"]   or 0) * 100, 2),
                "RV_Long_%":     round((result["latest_rv_long"]  or 0) * 100, 2),
                "Vol_Ratio":     result["latest_vol_ratio"],
                "EWMA_Vol_%":    round((result["latest_ewma_vol"] or 0) * 100, 2),
                "Skewness":      result["latest_skew"],
                "Kurtosis":      result["latest_kurt"],
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("RV_Med_%", ascending=False).reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def get_portfolio_vol_surface(self) -> pd.DataFrame:
        """
        Computes a cross-asset volatility surface snapshot.
        Shows which assets are in which vol regime right now.
        Useful input for the Portfolio Orchestrator regime detection.
        """
        rows = []
        for ticker in self.prices.columns:
            ind    = self.indicators.compute_all(self.prices[ticker])
            latest = ind.dropna(subset=["rv_medium"]).iloc[-1] \
                     if not ind.dropna(subset=["rv_medium"]).empty else None
            if latest is None:
                continue
            rows.append({
                "Ticker":      ticker,
                "Vol_Regime":  latest["vol_regime"],
                "RV_Med":      round(latest["rv_medium"] * 100, 2),
                "Vol_Ratio":   round(latest["vol_ratio"], 3) if not pd.isna(latest["vol_ratio"]) else None,
                "Vol_Trend":   "↑ rising" if latest["vol_trend"] == 1 else "↓ falling",
                "Fat_Tails":   bool(latest["fat_tails"]),
                "High_VoV":    bool(latest["high_vov"]),
                "ATR_Expand":  bool(latest["atr_expand"]),
            })

        return pd.DataFrame(rows)

    # ----------------------------------------------------------
    def get_backtest_signals(self, ticker: str) -> pd.Series:
        """Returns position series compatible with BacktestEngine."""
        result = self.run(ticker)
        return result["signals"]["position"]
