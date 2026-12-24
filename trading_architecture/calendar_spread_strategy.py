"""
calendar_spread_strategy.py
===========================
Trades the spread between short-term and long-term price momentum of the
same asset — effectively a "term structure" mean reversion strategy.

Concept
-------
Instead of trading asset A vs asset B, we construct a synthetic spread for
a single asset using two different lookback windows. The short-window price
captures recent behaviour; the long-window price captures the slow drift.
When short-term prices deviate significantly from their long-term trend,
they tend to snap back — just like a cointegrated pair.

Why this works
--------------
Assets share a cointegration relationship with themselves across time. A
company's fundamental value changes slowly; short-term prices overshoot
that value regularly. This is the oldest form of mean reversion and is
remarkably robust because it requires no second asset — there's no
cointegration to break down.

Integration
-----------
Same interface as MeanReversionStrategy. BacktestEngine accepts the output
directly. The orchestrator can treat it like any other strategy.
"""

import pandas as pd
import numpy as np

# ── Numba kernel import ───────────────────────────────────────────────────
try:
    from monte_carlo_engine import _carry_position as _carry_pos
    _KERNELS = True
except ImportError:
    _KERNELS = False
from stat_cache import cached_adfuller, memo_stat   # content-keyed, bit-identical
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class CalendarSpreadParams:

    # --- Spread construction ---
    short_window:    int   = 20     # Fast MA — captures recent price level
    long_window:     int   = 63     # Slow MA — captures trend / fair value
    lookback_window: int   = 60     # Rolling window for z-score normalisation

    # --- Entry / exit thresholds ---
    entry_z:  float = 2.0           # Open trade when spread > N std devs from mean
    exit_z:   float = 0.0           # Close when spread returns to mean
    stop_z:   float = 3.5           # Stop-loss if spread blows out further

    # --- Quality filters ---
    adf_pvalue_threshold: float = 0.05   # Spread must be stationary
    min_half_life:        float = 3.0    # Spread must revert fast enough to trade
    max_half_life:        float = 30.0   # Spread must not take too long to revert
    hurst_threshold:      float = 0.48   # Spread must show mean-reverting character

    # --- Universe ---
    min_history:          int   = 126    # Minimum days of price history needed

    # --- Risk ---
    capital_per_trade:    float = 0.08   # Slightly smaller than MR; same-asset, less hedge
    use_vol_targeting:    bool  = True
    vol_target_pct:       float = 0.01

    # --- Allowed regimes ---
    allowed_regimes: list = field(default_factory=lambda: [
        "MEAN_REVERTING", "LOW_VOL", "UNKNOWN"
    ])

    verbose: bool = False


# ============================================================
#  SPREAD BUILDER
# ============================================================

class CalendarSpreadBuilder:
    """
    Constructs a synthetic spread for a single asset using two moving
    averages of different lengths.

    Spread = MA(short) - MA(long)

    When short > long: asset is expensive relative to its slower trend → short
    When short < long: asset is cheap relative to its slower trend → long
    """

    def __init__(self, params: CalendarSpreadParams):
        self.p = params

    def build(self, prices: pd.Series) -> pd.Series:
        ma_short = prices.rolling(self.p.short_window).mean()
        ma_long  = prices.rolling(self.p.long_window).mean()
        spread   = ma_short - ma_long
        return spread.dropna()


# ============================================================
#  OU FILTER — same logic as MeanReversionStrategy
# ============================================================

class OUFilter:
    """
    Tests whether a spread series satisfies the Ornstein-Uhlenbeck
    mean-reversion conditions needed for profitable calendar spread trading.
    """

    def __init__(self, params: CalendarSpreadParams):
        self.p = params

    def test(self, spread: pd.Series) -> dict:
        p = self.p

        # 1. ADF stationarity
        try:
            adf_stat, adf_pval, _, _, _, _ = cached_adfuller(spread, regression='c')
        except Exception:
            return {"passed": False, "reason": "ADF failed"}

        if adf_pval > p.adf_pvalue_threshold:
            return {"passed": False, "reason": f"ADF p={adf_pval:.3f} > {p.adf_pvalue_threshold}"}

        # 2. Half-life from OU calibration
        spread_lag  = spread.shift(1).dropna()
        spread_diff = spread.diff().dropna()
        common      = spread_lag.index.intersection(spread_diff.index)
        x = spread_lag.loc[common].values.reshape(-1, 1)
        y = spread_diff.loc[common].values

        try:
            import numpy.linalg as la
            X      = np.hstack([x, np.ones((len(x), 1))])
            coeffs = la.lstsq(X, y, rcond=None)[0]
            kappa  = -coeffs[0]
            if kappa <= 0:
                return {"passed": False, "reason": f"kappa={kappa:.4f} <= 0 (not MR)"}
            half_life = np.log(2) / kappa
        except Exception:
            return {"passed": False, "reason": "OU calibration failed"}

        if half_life < p.min_half_life:
            return {"passed": False, "reason": f"Half-life {half_life:.1f}d < min {p.min_half_life}d"}
        if half_life > p.max_half_life:
            return {"passed": False, "reason": f"Half-life {half_life:.1f}d > max {p.max_half_life}d"}

        # 3. Hurst exponent
        hurst = self._hurst(spread)
        if hurst > p.hurst_threshold:
            return {"passed": False, "reason": f"Hurst={hurst:.3f} > threshold {p.hurst_threshold}"}

        return {
            "passed":    True,
            "adf_pval":  round(adf_pval,  4),
            "half_life": round(half_life,  2),
            "kappa":     round(kappa,      4),
            "hurst":     round(hurst,      4),
        }

    @staticmethod
    def _hurst(series: pd.Series, min_n: int = 20) -> float:
        n = len(series)
        if n < min_n:
            return 0.5
        arr = series.values

        def _compute():
            lags = range(2, min(50, n // 2))
            tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
            tau  = [max(t, 1e-8) for t in tau]
            try:
                poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
                return round(float(poly[0]), 4)
            except Exception:
                return 0.5

        return memo_stat(("hurst_cal", min_n), arr, _compute)


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class CalendarSignalGenerator:
    """
    Generates long/short signals from z-score of the calendar spread.

    Position conventions
    --------------------
    +1 = long  (spread is cheap — short MA < long MA — expect bounce up)
    -1 = short (spread is expensive — short MA > long MA — expect pull back)
     0 = flat
    """

    def __init__(self, params: CalendarSpreadParams):
        self.p = params

    def generate(self, spread: pd.Series) -> pd.DataFrame:
        p = self.p

        rolling_mean = spread.rolling(p.lookback_window).mean()
        rolling_std  = spread.rolling(p.lookback_window).std().clip(lower=1e-8)
        zscore       = (spread - rolling_mean) / rolling_std

        # Build raw signal array from zscore thresholds — vectorised
        raw_arr = np.where(zscore.values < -p.entry_z,  1,
                  np.where(zscore.values >  p.entry_z, -1, 0)).astype(np.int8)
        z_arr   = zscore.values.astype(np.float64)

        if _KERNELS:
            pos_arr = _carry_pos(raw_arr, z_arr,
                                  stop_z=float(p.stop_z),
                                  exit_z=float(p.exit_z))
        else:
            pos_arr  = np.zeros(len(z_arr), dtype=np.int8)
            in_pos   = np.int8(0)
            for i in range(len(z_arr)):
                z = z_arr[i]
                if z != z:
                    pos_arr[i] = np.int8(0)
                    continue
                if in_pos == 0:
                    if z < -p.entry_z:
                        in_pos = np.int8(1)
                    elif z > p.entry_z:
                        in_pos = np.int8(-1)
                elif in_pos == 1:
                    if z > -p.exit_z or z > p.stop_z:
                        in_pos = np.int8(0)
                elif in_pos == -1:
                    if z < p.exit_z or z < -p.stop_z:
                        in_pos = np.int8(0)
                pos_arr[i] = in_pos

        position   = pd.Series(pos_arr.astype(float), index=spread.index)
        raw_signal = pd.Series(z_arr, index=spread.index)

        signals = pd.DataFrame({
            "position":   position,
            "zscore":     zscore,
            "spread":     spread,
            "regime_ok":  True,
            "raw_signal": raw_signal,
        })
        return signals


# ============================================================
#  MAIN STRATEGY CLASS
# ============================================================

class CalendarSpreadStrategy:
    """
    Full calendar spread strategy. Mirrors the interface of
    MeanReversionStrategy so it plugs directly into BacktestEngine
    and the PortfolioOrchestrator.

    Usage
    -----
    strategy = CalendarSpreadStrategy(prices, CalendarSpreadParams())
    result   = strategy.run("GLD")      # single asset
    summary  = strategy.run_all()       # all assets, returns DataFrame
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[CalendarSpreadParams] = None):
        self.prices  = prices
        self.p       = params or CalendarSpreadParams()
        self.builder = CalendarSpreadBuilder(self.p)
        self.ou      = OUFilter(self.p)
        self.sig_gen = CalendarSignalGenerator(self.p)
        self._results: dict = {}

    # ----------------------------------------------------------
    def run(self, ticker: str) -> dict:
        """
        Run for a single asset. Returns a dict compatible with
        BacktestEngine.run().
        """
        p = self.p

        if ticker not in self.prices.columns:
            return {"passed_filters": False, "reason": f"{ticker} not in prices"}

        price_series = self.prices[ticker].dropna()

        if len(price_series) < p.min_history:
            return {
                "passed_filters": False,
                "reason": f"Insufficient history ({len(price_series)} < {p.min_history})"
            }

        # Build spread
        spread = self.builder.build(price_series)

        # Run OU filter
        ou_result = self.ou.test(spread)

        if p.verbose:
            status = "PASS" if ou_result["passed"] else f"FAIL: {ou_result.get('reason','')}"
            print(f"  [CalSpread] {ticker}: {status}")

        # Generate signals regardless of filter (dashboard may want to see z-scores)
        signals = self.sig_gen.generate(spread)

        result = {
            "asset_y":        ticker,
            "asset_x":        f"MA{p.short_window}_MA{p.long_window}",
            "spread":         spread,
            "signals":        signals,
            "passed_filters": ou_result["passed"],
            "ou_result":      ou_result,
            "half_life":      ou_result.get("half_life"),
            "hurst":          ou_result.get("hurst"),
            "latest_z":       float(signals["zscore"].iloc[-1])
                              if not signals["zscore"].empty else 0.0,
            "current_position": int(signals["position"].iloc[-1])
                                if not signals["position"].empty else 0,
        }

        self._results[ticker] = result
        return result

    # ----------------------------------------------------------
    def run_all(self) -> pd.DataFrame:
        """
        Run on all tickers. Returns a summary DataFrame sorted by |latest_z|.
        """
        rows = []
        for ticker in self.prices.columns:
            res = self.run(ticker)
            rows.append({
                "Ticker":     ticker,
                "Passed":     res["passed_filters"],
                "Half_Life":  res.get("half_life"),
                "Hurst":      res.get("hurst"),
                "Latest_Z":   res.get("latest_z"),
                "Position":   res.get("current_position", 0),
                "Reason":     res.get("ou_result", {}).get("reason", ""),
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Passed", ascending=False)
        return df

    # ----------------------------------------------------------
    def get_backtest_signals(self, ticker: str) -> pd.Series:
        """Returns position series for direct BacktestEngine compatibility."""
        if ticker not in self._results:
            self.run(ticker)
        res = self._results.get(ticker, {})
        sigs = res.get("signals")
        if sigs is None or sigs.empty:
            return pd.Series(0, index=self.prices.index)
        return sigs["position"].reindex(self.prices.index).fillna(0)
