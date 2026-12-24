import pandas as pd
import numpy as np

# ── Numba kernels (graceful fallback if not installed) ────────────────────
try:
    from monte_carlo_engine import _carry_rsi_position, _carry_bb_position
    _KERNELS = True
except ImportError:
    _KERNELS = False
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from dataclasses import dataclass, field
from typing import Optional
import hashlib


# ── Diagnostic cache ──────────────────────────────────────────────────────
# The OU diagnostics (ADF, Hurst, half-life) depend ONLY on the input price
# slice — never on entry_z / lookback_window / exit thresholds. During
# walk-forward optimisation the same slice is fed through every parameter
# combination, so these expensive tests (adfuller runs ~16 regressions per
# call via AIC auto-lag) were recomputed identically dozens of times.
# Keying the result on a content hash of the series makes every repeat a
# dict lookup. The returned value is bit-identical to recomputation.
_DIAG_CACHE: dict = {}
_DIAG_CACHE_MAX = 8192


def _series_key(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.blake2b(a.tobytes(), digest_size=16).digest()


def _diag_cached(kind: str, key: bytes, compute):
    full = (kind, key)
    hit = _DIAG_CACHE.get(full)
    if hit is not None:
        return hit
    val = compute()
    if len(_DIAG_CACHE) >= _DIAG_CACHE_MAX:
        for k in list(_DIAG_CACHE.keys())[: _DIAG_CACHE_MAX // 8]:
            _DIAG_CACHE.pop(k, None)
    _DIAG_CACHE[full] = val
    return val


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class ExpandedMRParams:

    # ── OU parameters (carried over from MeanReversionStrategy) ──
    lookback_window:         int   = 60
    entry_z:                 float = 2.0
    exit_z:                  float = 0.0
    stop_z:                  float = 3.5
    max_half_life:           float = 20.0
    min_half_life:           float = 2.0
    adf_pvalue_threshold:    float = 0.05
    hurst_threshold:         float = 0.45
    use_regime_filter:       bool  = True
    trend_ma_window:         int   = 50
    trend_slope_threshold:   float = 0.001
    use_rolling_zscore:      bool  = True
    vol_window:              int   = 20

    # ── RSI reversion parameters ──────────────────────────────
    rsi_window:              int   = 14    # RSI period
    rsi_oversold:            float = 30.0  # RSI below this = oversold → long signal
    rsi_overbought:          float = 70.0  # RSI above this = overbought → short signal
    rsi_exit_neutral_low:    float = 45.0  # Exit long when RSI recovers to here
    rsi_exit_neutral_high:   float = 55.0  # Exit short when RSI recovers to here
    rsi_confirm_window:      int   = 3     # RSI must stay oversold/overbought N days

    # ── Bollinger Band reversion parameters ───────────────────
    bb_window:               int   = 20    # Rolling mean window
    bb_std:                  float = 2.0   # Band width in standard deviations
    bb_exit_std:             float = 0.5   # Exit when price returns within this band
    bb_confirm_candles:      int   = 2     # Price must close outside band N days to enter

    # ── Signal combination ────────────────────────────────────
    # Which methods are active
    use_ou:                  bool  = True
    use_rsi:                 bool  = True
    use_bollinger:           bool  = True

    # Combination mode
    # "any"      : fire if ANY method signals  (more signals, more noise)
    # "majority" : fire if 2+ methods agree    (balanced)
    # "all"      : fire only if ALL agree      (high conviction, fewer signals)
    combination_mode:        str   = "any"

    # Signal strength weighting (used in scoring)
    ou_weight:               float = 0.50
    rsi_weight:              float = 0.25
    bb_weight:               float = 0.25


# ============================================================
#  OU MEAN REVERSION ENGINE  (from original MeanReversionStrategy)
# ============================================================

class OUReversionEngine:
    """
    Ornstein-Uhlenbeck mean reversion on a spread or single asset.
    Identical logic to the original MeanReversionStrategy — extracted
    here as a composable component.
    """

    def __init__(self, params: ExpandedMRParams):
        self.p = params

    def compute(self, series: pd.Series) -> pd.DataFrame:
        p  = self.p
        df = pd.DataFrame(index=series.index)
        df["price"] = series

        # Rolling z-score
        if p.use_rolling_zscore:
            ma  = series.rolling(p.lookback_window).mean()
            std = series.rolling(p.lookback_window).std()
            df["ou_zscore"] = (series - ma) / std.replace(0, np.nan)
        else:
            df["ou_zscore"] = (series - series.mean()) / series.std()

        # OU diagnostics
        ou        = self._calibrate_ou(series)
        adf_pval  = self._adf(series)
        hurst     = self._hurst(series)
        hl        = ou["half_life"]

        passes = (
            adf_pval  < p.adf_pvalue_threshold and
            hurst     < p.hurst_threshold       and
            p.min_half_life <= hl <= p.max_half_life
        )

        df["ou_passes"]   = passes
        df["ou_halflife"] = hl
        df["ou_hurst"]    = hurst
        df["ou_adf_pval"] = adf_pval

        # Regime filter
        ma_slope        = series.rolling(p.trend_ma_window).mean().diff()
        df["ou_regime_ok"] = ma_slope.abs() < p.trend_slope_threshold

        # Raw signal
        df["ou_signal"] = 0
        if passes:
            df.loc[df["ou_zscore"] < -p.entry_z, "ou_signal"] =  1
            df.loc[df["ou_zscore"] >  p.entry_z, "ou_signal"] = -1
            if p.use_regime_filter:
                df.loc[~df["ou_regime_ok"], "ou_signal"] = 0

        return df

    def _calibrate_ou(self, series: pd.Series) -> dict:
        series = series.dropna()

        def _compute():
            lag      = series.shift(1).dropna()
            now      = series.iloc[1:]
            n        = min(len(lag), len(now))
            lag, now_ = lag.iloc[:n], now.iloc[:n]
            x        = sm.add_constant(lag)
            try:
                model = sm.OLS(now_, x).fit()
                b     = model.params.iloc[1]
                b     = np.clip(b, 1e-6, 1 - 1e-6)
                kappa = -np.log(b)
                hl    = np.log(2) / kappa
            except Exception:
                hl = np.inf
            return {"half_life": hl}

        return _diag_cached("ou", _series_key(series.values), _compute)

    def _adf(self, series: pd.Series) -> float:
        s = series.dropna()

        def _compute():
            try:
                return adfuller(s)[1]
            except Exception:
                return 1.0

        return _diag_cached("adf", _series_key(s.values), _compute)

    def _hurst(self, series: pd.Series, max_lag: int = 20) -> float:
        arr  = series.dropna().values
        if len(arr) < max_lag * 2:
            return 0.5

        def _compute():
            lags = range(2, max_lag)
            tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
            try:
                poly = np.polyfit(np.log(lags), np.log(tau), 1)
                return float(poly[0])
            except Exception:
                return 0.5

        return _diag_cached(("hurst", max_lag), _series_key(arr), _compute)


# ============================================================
#  RSI REVERSION ENGINE
# ============================================================

class RSIReversionEngine:
    """
    RSI-based mean reversion for single assets.

    Logic
    -----
    RSI measures the speed and magnitude of recent price changes on a
    0–100 scale. Extreme readings indicate price has moved too far too
    fast and is likely to revert:

    RSI < oversold (30)   → asset has been sold off too aggressively → LONG
    RSI > overbought (70) → asset has been bought up too aggressively → SHORT

    Confirmation filter
    -------------------
    RSI must stay in extreme territory for rsi_confirm_window consecutive
    days before entry — avoids whipsawing on brief spikes.

    Exit
    ----
    Exit when RSI returns to the neutral zone (45–55), not at the opposite
    extreme — taking profit on the reversion, not waiting for a full cycle.

    Why this complements OU
    -----------------------
    OU requires two cointegrated assets and a stationary spread.
    RSI reversion works on ANY single asset — much wider applicability.
    They are independent signals: OU can be flat while RSI fires.
    """

    def __init__(self, params: ExpandedMRParams):
        self.p = params

    def compute(self, prices: pd.Series) -> pd.DataFrame:
        # RSI output depends only on the price series + RSI params (never on
        # entry_z / lookback_window), so during walk-forward the same result
        # is requested once per parameter combo. Cache on content + params.
        p   = self.p
        key = _series_key(np.append(
            prices.to_numpy(dtype=float),
            [p.rsi_window, p.rsi_oversold, p.rsi_overbought, p.rsi_confirm_window,
             p.rsi_exit_neutral_low, p.rsi_exit_neutral_high],
        ))
        return _diag_cached("rsi_df", key, lambda: self._compute_impl(prices)).copy()

    def _compute_impl(self, prices: pd.Series) -> pd.DataFrame:
        p  = self.p
        df = pd.DataFrame(index=prices.index)
        df["price"] = prices

        # ── RSI calculation ──────────────────────────────────
        delta    = prices.diff()
        gain     = delta.clip(lower=0)
        loss     = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=p.rsi_window - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=p.rsi_window - 1, adjust=False).mean()
        rs       = avg_gain / avg_loss.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))
        # 2026-07-19: same clamp as momentum's RSI — avg_loss == 0 must read
        # 100 (or 50 on a flat series), not NaN, else zone filters silently
        # pass during loss-free run-ups.
        df["rsi"] = df["rsi"].where(avg_loss > 0,
                                    np.where(avg_gain > 0, 100.0, 50.0))

        # ── Zone classification ──────────────────────────────
        df["rsi_oversold"]   = df["rsi"] < p.rsi_oversold
        df["rsi_overbought"] = df["rsi"] > p.rsi_overbought

        # ── Confirmation: must stay in zone N consecutive days ──
        df["rsi_oversold_confirmed"]   = (
            df["rsi_oversold"]
            .rolling(p.rsi_confirm_window)
            .sum() >= p.rsi_confirm_window
        )
        df["rsi_overbought_confirmed"] = (
            df["rsi_overbought"]
            .rolling(p.rsi_confirm_window)
            .sum() >= p.rsi_confirm_window
        )

        # ── Raw signals ──────────────────────────────────────
        df["rsi_signal"] = 0
        df.loc[df["rsi_oversold_confirmed"],   "rsi_signal"] =  1
        df.loc[df["rsi_overbought_confirmed"],  "rsi_signal"] = -1

        # ── Position with exit logic ─────────────────────────
        rsi_arr = df["rsi"].values.astype(np.float64)
        raw_arr = df["rsi_signal"].values.astype(np.int8)

        if _KERNELS:
            df["rsi_position"] = _carry_rsi_position(
                rsi_arr, raw_arr,
                float(p.rsi_exit_neutral_low),
                float(p.rsi_exit_neutral_high)
            )
        else:
            position  = 0
            positions = []
            for i in range(len(rsi_arr)):
                r   = rsi_arr[i]
                raw = int(raw_arr[i])
                if r != r:
                    positions.append(0)
                    continue
                if position == 1 and r >= p.rsi_exit_neutral_low:
                    position = 0
                elif position == -1 and r <= p.rsi_exit_neutral_high:
                    position = 0
                elif raw != 0 and position == 0:
                    position = raw
                positions.append(position)
            df["rsi_position"] = positions
        return df


# ============================================================
#  BOLLINGER BAND REVERSION ENGINE
# ============================================================

class BollingerReversionEngine:
    """
    Bollinger Band mean reversion for single assets.

    Logic
    -----
    Bollinger Bands define a dynamic envelope around the rolling mean.
    When price touches or crosses a band, it has statistically deviated
    from its recent average — reversion to the mean is expected.

    Upper band touch → price too high relative to recent range → SHORT
    Lower band touch → price too low relative to recent range → LONG

    Confirmation filter
    -------------------
    Price must close outside the band for bb_confirm_candles consecutive
    days — avoids false signals from single-day spikes.

    Exit
    ----
    Exit when price returns within bb_exit_std bands of the mean —
    tighter than the entry band to lock in most of the reversion move.

    Why this complements OU and RSI
    --------------------------------
    Bollinger is purely price-range based — no spread, no momentum ratio.
    It catches mean reversion from a different angle:
    - OU   : statistical spread dynamics between two assets
    - RSI  : momentum exhaustion (relative strength)
    - BB   : price deviation from its own rolling average (absolute range)
    All three can agree or disagree independently, giving a richer signal.
    """

    def __init__(self, params: ExpandedMRParams):
        self.p = params

    def compute(self, prices: pd.Series) -> pd.DataFrame:
        # Bollinger output depends only on the price series + BB params, not on
        # the grid-searched entry_z / lookback_window. Cache on content + params.
        p   = self.p
        key = _series_key(np.append(
            prices.to_numpy(dtype=float),
            [p.bb_window, p.bb_std, p.bb_exit_std, p.bb_confirm_candles],
        ))
        return _diag_cached("bb_df", key, lambda: self._compute_impl(prices)).copy()

    def _compute_impl(self, prices: pd.Series) -> pd.DataFrame:
        p  = self.p
        df = pd.DataFrame(index=prices.index)
        df["price"] = prices

        # ── Bollinger Bands ──────────────────────────────────
        ma          = prices.rolling(p.bb_window).mean()
        std         = prices.rolling(p.bb_window).std()
        df["bb_mid"]   = ma
        df["bb_upper"] = ma + p.bb_std    * std
        df["bb_lower"] = ma - p.bb_std    * std
        df["bb_exit_upper"] = ma + p.bb_exit_std * std
        df["bb_exit_lower"] = ma - p.bb_exit_std * std

        # ── Band position ────────────────────────────────────
        df["above_upper"] = prices > df["bb_upper"]
        df["below_lower"] = prices < df["bb_lower"]

        # ── Confirmation: N consecutive days outside band ────
        df["above_confirmed"] = (
            df["above_upper"]
            .rolling(p.bb_confirm_candles)
            .sum() >= p.bb_confirm_candles
        )
        df["below_confirmed"] = (
            df["below_lower"]
            .rolling(p.bb_confirm_candles)
            .sum() >= p.bb_confirm_candles
        )

        # ── Percent B (position within bands, 0=lower, 1=upper) ──
        band_width       = df["bb_upper"] - df["bb_lower"]
        df["percent_b"]  = (prices - df["bb_lower"]) / band_width.replace(0, np.nan)

        # ── Band width (normalised volatility measure) ────────
        df["bb_width"] = band_width / ma.replace(0, np.nan)

        # ── Raw signals ──────────────────────────────────────
        df["bb_signal"] = 0
        df.loc[df["below_confirmed"], "bb_signal"] =  1   # long at lower band
        df.loc[df["above_confirmed"], "bb_signal"] = -1   # short at upper band

        # ── Position with exit logic ─────────────────────────
        price_arr  = df["price"].values.astype(np.float64)
        raw_arr    = df["bb_signal"].values.astype(np.int8)
        eu_arr     = df["bb_exit_upper"].values.astype(np.float64)
        el_arr     = df["bb_exit_lower"].values.astype(np.float64)

        if _KERNELS:
            df["bb_position"] = _carry_bb_position(price_arr, raw_arr, eu_arr, el_arr)
        else:
            position  = 0
            positions = []
            for i in range(len(price_arr)):
                pr  = price_arr[i]
                raw = int(raw_arr[i])
                eu  = eu_arr[i]
                el  = el_arr[i]
                if pr != pr or eu != eu:
                    positions.append(0)
                    continue
                if position == 1 and pr >= el:
                    position = 0
                elif position == -1 and pr <= eu:
                    position = 0
                elif raw != 0 and position == 0:
                    position = raw
                positions.append(position)
            df["bb_position"] = positions
        return df


# ============================================================
#  SIGNAL COMBINER
# ============================================================

class MRSignalCombiner:
    """
    Combines signals from OU, RSI, and Bollinger into a single
    position series using the configured combination mode.

    Also produces a composite signal strength score (0–1)
    which can be used by the backtest engine for position sizing.

    Combination modes
    -----------------
    any      : position = 1 if any method is long (or -1 if any short)
               Maximises signal frequency. Best when methods are calibrated
               independently and each has its own edge.

    majority : position = direction that 2+ methods agree on
               Balances signal frequency vs quality.

    all      : position = direction only when all active methods agree
               Highest conviction, fewest trades. Best for lower-frequency
               strategies where quality matters more than quantity.

    Conflict handling
    -----------------
    If methods disagree (e.g. OU says long, RSI says short):
    - "any" mode: takes the direction of the highest-weight method
    - "majority" / "all" mode: stays flat (no conflicting position)
    """

    def __init__(self, params: ExpandedMRParams):
        self.p = params

    def combine(
        self,
        ou_df:  pd.DataFrame,
        rsi_df: pd.DataFrame,
        bb_df:  pd.DataFrame,
    ) -> pd.DataFrame:

        p = self.p

        # Align all on common index
        idx = ou_df.index

        # 2026-07-19 fix: vote on the STATEFUL positions (rsi_position /
        # bb_position — entry + hold + documented neutral-zone exits), not the
        # raw entry conditions. Voting on entry signals made positions vanish
        # the moment the entry condition faded, so the exit logic the engines
        # carefully compute never governed a single trade. OU has no stateful
        # series (entry-style only; it near-never fires on single assets since
        # raw prices aren't stationary) and keeps its raw signal.
        ou_pos  = ou_df["ou_signal"].reindex(idx).fillna(0)     if p.use_ou        else pd.Series(0, index=idx)
        rsi_pos = rsi_df["rsi_position"].reindex(idx).fillna(0) if p.use_rsi       else pd.Series(0, index=idx)
        bb_pos  = bb_df["bb_position"].reindex(idx).fillna(0)   if p.use_bollinger else pd.Series(0, index=idx)

        combined = pd.DataFrame(index=idx)
        combined["ou_signal"]  = ou_pos
        combined["rsi_signal"] = rsi_pos
        combined["bb_signal"]  = bb_pos

        # ── Composite score ──────────────────────────────────
        combined["signal_score"] = (
            p.ou_weight  * ou_pos  +
            p.rsi_weight * rsi_pos +
            p.bb_weight  * bb_pos
        )

        # ── Combined position — fully vectorised ─────────────
        # Extract signal arrays once; no per-row Python interpreter overhead
        ou_arr  = combined["ou_signal"].values.astype(np.float64)  if p.use_ou        else np.zeros(len(combined))
        rsi_arr = combined["rsi_signal"].values.astype(np.float64) if p.use_rsi       else np.zeros(len(combined))
        bb_arr  = combined["bb_signal"].values.astype(np.float64)  if p.use_bollinger else np.zeros(len(combined))

        mode     = p.combination_mode
        n_active = int(p.use_ou) + int(p.use_rsi) + int(p.use_bollinger)

        # Weighted vote per direction — shape (n,) arrays, no Python loop
        long_w  = (
            (ou_arr  ==  1).astype(float) * (p.ou_weight  if p.use_ou        else 0.0) +
            (rsi_arr ==  1).astype(float) * (p.rsi_weight if p.use_rsi       else 0.0) +
            (bb_arr  ==  1).astype(float) * (p.bb_weight  if p.use_bollinger else 0.0)
        )
        short_w = (
            (ou_arr  == -1).astype(float) * (p.ou_weight  if p.use_ou        else 0.0) +
            (rsi_arr == -1).astype(float) * (p.rsi_weight if p.use_rsi       else 0.0) +
            (bb_arr  == -1).astype(float) * (p.bb_weight  if p.use_bollinger else 0.0)
        )
        n_long  = ((ou_arr ==  1).astype(int) + (rsi_arr ==  1).astype(int) + (bb_arr ==  1).astype(int))
        n_short = ((ou_arr == -1).astype(int) + (rsi_arr == -1).astype(int) + (bb_arr == -1).astype(int))

        if mode == "any":
            pos = np.where(long_w > short_w, 1, np.where(short_w > long_w, -1, 0))
        elif mode == "majority":
            pos = np.where((n_long  >= 2) & (n_long  > n_short),  1,
                  np.where((n_short >= 2) & (n_short > n_long),  -1, 0))
        elif mode == "all":
            pos = np.where(n_long  == n_active,  1,
                  np.where(n_short == n_active, -1, 0))
        else:
            pos = np.zeros(len(combined), dtype=int)

        combined["position"]     = pos.astype(int)
        combined["ou_position"]  = ou_df.get("ou_signal",   pd.Series(0, index=idx)).reindex(idx).fillna(0).astype(int)
        combined["rsi_position"] = rsi_df.get("rsi_position", pd.Series(0, index=idx)).reindex(idx).fillna(0).astype(int)
        combined["bb_position"]  = bb_df.get("bb_position",   pd.Series(0, index=idx)).reindex(idx).fillna(0).astype(int)

        # Add key indicators for inspection
        combined["rsi"]        = rsi_df["rsi"].reindex(idx)
        combined["bb_upper"]   = bb_df["bb_upper"].reindex(idx)
        combined["bb_lower"]   = bb_df["bb_lower"].reindex(idx)
        combined["bb_width"]   = bb_df["bb_width"].reindex(idx)
        combined["percent_b"]  = bb_df["percent_b"].reindex(idx)
        combined["ou_zscore"]  = ou_df["ou_zscore"].reindex(idx)

        return combined


# ============================================================
#  EXPANDED MEAN REVERSION STRATEGY — MAIN CLASS
# ============================================================

class ExpandedMeanReversionStrategy:
    """
    Full expanded mean reversion strategy combining three independent methods:

    1. OU (Ornstein-Uhlenbeck)  — spread-based, requires cointegrated pair
    2. RSI Reversion             — single-asset, momentum exhaustion
    3. Bollinger Band Reversion  — single-asset, price deviation from mean

    Can be run on a single asset (RSI + BB only, OU optional)
    or on a spread between two assets (all three methods).

    Usage
    -----
    strategy = ExpandedMeanReversionStrategy(prices, params)
    result   = strategy.run("AAPL")              # single asset
    result   = strategy.run("QQQ", "SP500")      # spread (OU active)
    summary  = strategy.run_all()                # all tickers
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[ExpandedMRParams] = None):
        self.prices   = prices
        self.params   = params or ExpandedMRParams()
        self.ou_engine  = OUReversionEngine(self.params)
        self.rsi_engine = RSIReversionEngine(self.params)
        self.bb_engine  = BollingerReversionEngine(self.params)
        self.combiner   = MRSignalCombiner(self.params)

    # ----------------------------------------------------------
    def run(self, ticker_y: str, ticker_x: Optional[str] = None) -> dict:
        """
        Full pipeline.

        Parameters
        ----------
        ticker_y : primary asset (or Y leg of spread)
        ticker_x : optional — if provided, uses spread Y - beta*X for OU
        """
        prices_y = self.prices[ticker_y]

        # Build spread for OU if pair provided
        if ticker_x and ticker_x in self.prices.columns:
            prices_x  = self.prices[ticker_x]
            x_const   = sm.add_constant(prices_x)
            model     = sm.OLS(prices_y, x_const).fit()
            beta      = model.params.iloc[1]
            series    = prices_y - beta * prices_x
            pair_label = f"{ticker_y}/{ticker_x}"
        else:
            series    = prices_y
            beta      = None
            pair_label = ticker_y

        # Run all three engines
        ou_df  = self.ou_engine.compute(series)
        rsi_df = self.rsi_engine.compute(prices_y)   # RSI always on raw price
        bb_df  = self.bb_engine.compute(prices_y)    # BB always on raw price

        # Combine
        combined = self.combiner.combine(ou_df, rsi_df, bb_df)

        # Latest snapshot
        latest = combined.dropna(subset=["rsi"]).iloc[-1] \
                 if not combined.dropna(subset=["rsi"]).empty else None

        return {
            "ticker":          ticker_y,
            "pair":            pair_label,
            "asset_y":         ticker_y,
            "asset_x":         ticker_x if ticker_x else "single",
            "beta":            beta,

            # Component DataFrames
            "ou_df":           ou_df,
            "rsi_df":          rsi_df,
            "bb_df":           bb_df,
            "combined":        combined,

            # For BacktestEngine compatibility
            "spread":          series,
            "signals":         combined[["position", "ou_signal", "rsi_signal",
                                         "bb_signal", "ou_zscore", "rsi",
                                         "percent_b", "signal_score"]].rename(
                                columns={"position": "position",
                                         "ou_zscore": "zscore"}
                                ).assign(regime_ok=True, raw_signal=combined["position"]),
            "position":        combined["position"],
            "passed_filters":  True,   # RSI + BB have no hard filters

            # Latest values
            "latest_position":  int(latest["position"])      if latest is not None else 0,
            "latest_rsi":       round(latest["rsi"], 2)      if latest is not None else None,
            "latest_ou_z":      round(latest["ou_zscore"], 4) if latest is not None and not pd.isna(latest["ou_zscore"]) else None,
            "latest_pct_b":     round(latest["percent_b"], 4) if latest is not None and not pd.isna(latest["percent_b"]) else None,
            "latest_score":     round(latest["signal_score"], 4) if latest is not None else None,
            "ou_passes":        bool(ou_df["ou_passes"].iloc[-1]) if not ou_df.empty else False,
        }

    # ----------------------------------------------------------
    def get_backtest_signals(self, ticker: str) -> pd.Series:
        """
        Returns the combined position series for a single asset.

        Matches the contract used by MomentumStrategy / VolatilityStrategy
        so the ML signal filter and BacktestEngine can consume expanded-MR
        output the same way. Previously absent — which silently disabled the
        ML filter for this strategy (every call raised AttributeError inside
        a try/except and produced no predictions).
        """
        result = self.run(ticker)
        return result["signals"]["position"]

    # ----------------------------------------------------------
    def run_all(self) -> pd.DataFrame:
        """
        Runs expanded MR on every asset as single-asset (RSI + BB).
        Returns summary table sorted by signal score.
        """
        rows = []
        for ticker in self.prices.columns:
            result = self.run(ticker)
            rows.append({
                "Ticker":       ticker,
                "Position":     result["latest_position"],
                "Signal_Score": result["latest_score"],
                "RSI":          result["latest_rsi"],
                "OU_Z":         result["latest_ou_z"],
                "Pct_B":        result["latest_pct_b"],
                "OU_Passes":    result["ou_passes"],
                "OU_Signal":    int(result["combined"]["ou_signal"].iloc[-1])  if not result["combined"].empty else 0,
                "RSI_Signal":   int(result["combined"]["rsi_signal"].iloc[-1]) if not result["combined"].empty else 0,
                "BB_Signal":    int(result["combined"]["bb_signal"].iloc[-1])  if not result["combined"].empty else 0,
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Signal_Score", ascending=False).reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def run_pairs(self) -> pd.DataFrame:
        """
        Runs expanded MR on all asset pairs (spread-based OU + RSI + BB).

        KNOWN LIMITATION (2026-07-19 audit): the pair beta is a full-sample
        OLS fit and the OU diagnostics (ADF/Hurst/half-life) are full-sample
        tests applied to all past dates — in-sample bias that flatters any
        backtest built on these spreads. Display/research output only; the
        report registered with the orchestrator comes from the single-asset
        path (rolling RSI/BB — no full-sample statistics).
        """
        import itertools
        rows = []
        tickers = self.prices.columns.tolist()

        for y, x in itertools.combinations(tickers, 2):
            result = self.run(y, x)
            rows.append({
                "Asset_Y":      y,
                "Asset_X":      x,
                "Position":     result["latest_position"],
                "Signal_Score": result["latest_score"],
                "OU_Passes":    result["ou_passes"],
                "OU_Signal":    int(result["combined"]["ou_signal"].iloc[-1])  if not result["combined"].empty else 0,
                "RSI_Signal":   int(result["combined"]["rsi_signal"].iloc[-1]) if not result["combined"].empty else 0,
                "BB_Signal":    int(result["combined"]["bb_signal"].iloc[-1])  if not result["combined"].empty else 0,
                "RSI":          result["latest_rsi"],
                "OU_Z":         result["latest_ou_z"],
                "Pct_B":        result["latest_pct_b"],
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Signal_Score", ascending=False).reset_index(drop=True)
        return df
