import pandas as pd
import numpy as np

# ── Numba kernel ─────────────────────────────────────────────────────────
try:
    from numba import njit as _njit
    _NUMBA = True
except ImportError:
    def _njit(*a, **k):
        def _w(fn): return fn
        return _w(a[0]) if a and callable(a[0]) else _w
    _NUMBA = False


@_njit
def _carry_momentum_position(raw_signal, ma_trend):
    """
    Stateful carry-forward for momentum strategy.
    Exits a long when ma_trend flips to -1 (bearish).
    Exits a short when ma_trend flips to +1 (bullish).
    Enters on raw_signal when no position is held.
    Dedicated kernel — no proxy encoding, exact logic match.
    """
    n         = len(raw_signal)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)
    for i in range(n):
        raw   = raw_signal[i]
        trend = ma_trend[i]
        if position == np.int8(1) and trend == -1:
            position = np.int8(0)
        elif position == np.int8(-1) and trend == 1:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0):
            position = raw
        positions[i] = position
    return positions
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class MomentumParams:

    # --- Lookback windows (multi-timeframe momentum) ---
    short_window: int   = 20       # Short-term momentum (1 month)
    medium_window: int  = 60       # Medium-term momentum (3 months)
    long_window: int    = 120      # Long-term momentum (6 months)
    signal_window: int  = 10       # Signal line smoothing window

    # --- Moving average crossover ---
    fast_ma: int        = 20       # Fast EMA for crossover signal
    slow_ma: int        = 50       # Slow EMA for crossover signal

    # --- RSI (momentum strength filter) ---
    rsi_window: int     = 14       # RSI calculation period
    rsi_upper: float    = 70.0     # Overbought threshold (block new longs)
    rsi_lower: float    = 30.0     # Oversold threshold (block new shorts)

    # --- MACD ---
    macd_fast: int      = 12       # MACD fast EMA
    macd_slow: int      = 26       # MACD slow EMA
    macd_signal: int    = 9        # MACD signal line

    # --- ATR (volatility-adjusted sizing) ---
    atr_window: int     = 14       # ATR period for position sizing

    # --- Rate of Change ---
    roc_window: int     = 20       # Rate of change period

    # --- Cross-sectional momentum ---
    cs_top_pct: float   = 0.33     # Long top 33% of assets by momentum score
    cs_bot_pct: float   = 0.33     # Short bottom 33% of assets by momentum score
    # Evaluate momentum as its cross-sectional PORTFOLIO (top tercile, monthly
    # rebalance) rather than a single-asset backtest. The single-asset run
    # produces 1–5 trades → a noise Sharpe (−1.30) that wrongly disabled the
    # strategy; the portfolio pools trades across the universe and its Sharpe
    # is statistically meaningful (and positive). This is the number the
    # orchestrator uses to decide momentum's allocation.
    use_cross_sectional_eval: bool = True
    # Trading days skipped at the RIGHT edge of the ranking windows — the
    # classic "12-1" construction (Jegadeesh-Titman): rank on the last 12
    # months of return but ignore the most recent month, because short-horizon
    # reversal contaminates it. The default composite weights that reversal
    # window at 20%, i.e. it deliberately buys the thing most likely to mean
    # revert next month.
    #
    # 2026-08-21: added as a KNOB, not as a new default, and put in the
    # walk-forward grid so the out-of-sample test decides it rather than
    # whoever last looked at a full-sample table. On this 8.6-year sample the
    # difference is not statistically separable either way (skip=21 scored
    # excess +2.93%/yr t=0.84 vs +1.17% t=0.37 for skip=0 — both far below
    # the t=2 bar), so the case for it rests on the published literature, not
    # on these numbers. 0 = the original behaviour.
    skip_recent_days: int = 0
    # Ranking signal for the cross-sectional book:
    #   "composite" — 0.50*long + 0.30*medium + 0.20*short (the deployed one)
    #   "12_1"      — a SINGLE cs_lookback_12_1 window ending skip_recent_days
    #                 bars back, i.e. textbook 12-1.
    # These are different animals, and skip_recent_days alone does NOT turn one
    # into the other: applied to the composite it just makes the 20-day leg a
    # month stale (measured: Sharpe 0.564 -> 0.394), because the point of 12-1
    # is a LONG lookback with the last month removed, not a lagged short one.
    cs_score_mode:    str = "composite"
    cs_lookback_12_1: int = 252

    # --- Signal confirmation ---
    require_ma_cross: bool   = True    # Require EMA crossover to confirm entry
    require_macd: bool       = True    # Require MACD crossover to confirm entry
    use_rsi_filter: bool     = True    # Block entries when RSI is extreme
    use_volume_filter: bool  = False   # Require volume confirmation (needs volume data)
    use_atr_sizing: bool     = True    # Scale signal strength by ATR

    # --- Entry / Exit ---
    momentum_threshold: float = 0.02  # Min ROC to qualify as momentum signal (2%)
    exit_ma_cross: bool       = True   # Exit when fast MA crosses back below slow MA


# ============================================================
#  CROSS-SECTIONAL RANKING FORMULA  (single source of truth)
# ============================================================

def cs_momentum_score(prices, p):
    """
    THE cross-sectional ranking formula. Returns (score, warmup_bars).

    Both consumers must call this and nothing else:
      * MomentumIndicators._momentum_score -> run_cross_sectional() ->
        cache["mom_cs"] -> execution_engine's target weights   (what TRADES)
      * run_cross_sectional_portfolio()                        (what is SCORED)

    Keeping them on one function is not tidiness — it is the 2026-08-21 audit
    finding in structural form. When those two paths can hold different
    formulas, the system validates one strategy and trades another, and
    nothing in the output makes that visible.

    Accepts a Series (one asset) or a DataFrame (the universe); pandas applies
    the same arithmetic to both.
    """
    skip = max(0, int(getattr(p, "skip_recent_days", 0)))
    if str(getattr(p, "cs_score_mode", "composite")) == "12_1":
        look  = int(getattr(p, "cs_lookback_12_1", 252))
        # P[t-skip] / P[t-look] - 1, vectorised.
        score = prices.pct_change(max(1, look - skip), fill_method=None).shift(skip)
        return score, look
    score = (0.50 * prices.pct_change(p.long_window,   fill_method=None)
             + 0.30 * prices.pct_change(p.medium_window, fill_method=None)
             + 0.20 * prices.pct_change(p.short_window,  fill_method=None))
    if skip:
        score = score.shift(skip)
    return score, p.long_window + skip


# ============================================================
#  INDICATORS
# ============================================================

class MomentumIndicators:
    """
    Computes all momentum indicators for a single price series.

    Indicators
    ----------
    ROC      : Rate of Change — raw price momentum
    EMA      : Fast/slow exponential moving averages
    MA Cross : Fast EMA crosses above/below slow EMA
    RSI      : Relative Strength Index — momentum strength + filter
    MACD     : MACD line, signal line, histogram — trend confirmation
    ATR      : Average True Range — volatility for position sizing
    """

    def __init__(self, params: MomentumParams):
        self.p = params

    # ----------------------------------------------------------
    def compute_all(self, prices: pd.Series) -> pd.DataFrame:
        """
        Returns a DataFrame with all indicators for one asset.
        """
        df = pd.DataFrame(index=prices.index)
        df["price"] = prices

        df = self._roc(df)
        df = self._ema_crossover(df)
        df = self._rsi(df)
        df = self._macd(df)
        df = self._atr(df)
        df = self._momentum_score(df)

        return df

    # ----------------------------------------------------------
    def _roc(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rate of Change: % price change over N periods.
        Measures raw momentum strength across three timeframes.
        """
        p = self.p
        df["roc_short"]  = df["price"].pct_change(p.short_window)
        df["roc_medium"] = df["price"].pct_change(p.medium_window)
        df["roc_long"]   = df["price"].pct_change(p.long_window)
        df["roc_signal"] = df["price"].pct_change(p.roc_window)
        return df

    # ----------------------------------------------------------
    def _ema_crossover(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        EMA crossover: fast EMA crosses slow EMA.
        Classic trend-following signal.
        fast > slow  → uptrend
        fast < slow  → downtrend
        """
        p = self.p
        df["ema_fast"] = df["price"].ewm(span=p.fast_ma, adjust=False).mean()
        df["ema_slow"] = df["price"].ewm(span=p.slow_ma, adjust=False).mean()

        df["ema_diff"]       = df["ema_fast"] - df["ema_slow"]
        df["ma_cross_long"]  = (df["ema_diff"] > 0) & (df["ema_diff"].shift(1) <= 0)
        df["ma_cross_short"] = (df["ema_diff"] < 0) & (df["ema_diff"].shift(1) >= 0)
        df["ma_trend"]       = np.where(df["ema_diff"] > 0, 1, -1)
        return df

    # ----------------------------------------------------------
    def _rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        RSI: measures speed and magnitude of recent price changes.
        Used here as a filter — blocks entries when momentum is exhausted.
        RSI > rsi_upper → overbought, block new longs
        RSI < rsi_lower → oversold, block new shorts
        """
        p      = self.p
        delta  = df["price"].diff()
        gain   = delta.clip(lower=0)
        loss   = (-delta).clip(lower=0)

        avg_gain = gain.ewm(com=p.rsi_window - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=p.rsi_window - 1, adjust=False).mean()

        rs         = avg_gain / avg_loss.replace(0, np.nan)
        df["rsi"]  = 100 - (100 / (1 + rs))
        # 2026-07-19: avg_loss == 0 made RSI NaN, so the overbought filter
        # silently passed exactly when it should bind hardest (a loss-free
        # run-up). Wilder's convention: RS → ∞ ⇒ RSI = 100; flat series
        # (no gains either) → neutral 50.
        df["rsi"]  = df["rsi"].where(avg_loss > 0,
                                     np.where(avg_gain > 0, 100.0, 50.0))

        df["rsi_overbought"] = df["rsi"] > p.rsi_upper
        df["rsi_oversold"]   = df["rsi"] < p.rsi_lower
        return df

    # ----------------------------------------------------------
    def _macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MACD: difference between fast and slow EMA.
        macd_line > signal_line  → bullish momentum
        macd_line < signal_line  → bearish momentum
        histogram = macd - signal (positive = strengthening uptrend)
        """
        p = self.p
        ema_fast = df["price"].ewm(span=p.macd_fast,   adjust=False).mean()
        ema_slow = df["price"].ewm(span=p.macd_slow,   adjust=False).mean()

        df["macd_line"]    = ema_fast - ema_slow
        df["macd_signal"]  = df["macd_line"].ewm(span=p.macd_signal, adjust=False).mean()
        df["macd_hist"]    = df["macd_line"] - df["macd_signal"]

        df["macd_cross_long"]  = (
            (df["macd_line"] > df["macd_signal"]) &
            (df["macd_line"].shift(1) <= df["macd_signal"].shift(1))
        )
        df["macd_cross_short"] = (
            (df["macd_line"] < df["macd_signal"]) &
            (df["macd_line"].shift(1) >= df["macd_signal"].shift(1))
        )
        df["macd_trend"] = np.where(df["macd_line"] > df["macd_signal"], 1, -1)
        return df

    # ----------------------------------------------------------
    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ATR: measures recent volatility as average of daily ranges.
        Used to scale signal strength — stronger signal in low-vol, 
        weaker in high-vol environments.
        """
        p      = self.p
        high   = df["price"].rolling(2).max()
        low    = df["price"].rolling(2).min()
        tr     = high - low
        df["atr"] = tr.rolling(p.atr_window).mean()
        df["atr_pct"] = df["atr"] / df["price"]   # normalised ATR
        return df

    # ----------------------------------------------------------
    def _momentum_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite momentum score combining all timeframes.
        Weighted: long (50%) + medium (30%) + short (20%)
        Used for cross-sectional ranking across assets.
        """
        # Delegates to the single source of truth so this path (which feeds
        # the EXECUTION layer) can never drift from the path the orchestrator
        # scores. See cs_momentum_score.
        score, _ = cs_momentum_score(df["price"], self.p)
        df["momentum_score"] = score.fillna(0)
        return df


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class MomentumSignalGenerator:
    """
    Converts indicators into trade signals using configurable confirmation gates.

    Signal logic (all conditions must pass):
    ─────────────────────────────────────────
    LONG:
        ROC > threshold
        + MA trend = bullish  (fast EMA > slow EMA)
        + MACD trend = bullish (optional)
        + RSI not overbought   (optional)

    SHORT:
        ROC < -threshold
        + MA trend = bearish
        + MACD trend = bearish (optional)
        + RSI not oversold     (optional)

    EXIT:
        MA cross reverses
    """

    def __init__(self, params: MomentumParams):
        self.p = params

    def generate(self, indicators: pd.DataFrame) -> pd.DataFrame:

        p    = self.p
        df   = indicators.copy()
        df["raw_signal"] = 0

        # ── LONG conditions ──────────────────────────────────
        long_cond = df["roc_signal"] > p.momentum_threshold
        long_cond = long_cond & (df["ma_trend"] == 1)

        if p.require_macd:
            long_cond = long_cond & (df["macd_trend"] == 1)

        if p.use_rsi_filter:
            long_cond = long_cond & (~df["rsi_overbought"])

        # ── SHORT conditions ─────────────────────────────────
        short_cond = df["roc_signal"] < -p.momentum_threshold
        short_cond = short_cond & (df["ma_trend"] == -1)

        if p.require_macd:
            short_cond = short_cond & (df["macd_trend"] == -1)

        if p.use_rsi_filter:
            short_cond = short_cond & (~df["rsi_oversold"])

        df.loc[long_cond,  "raw_signal"] =  1
        df.loc[short_cond, "raw_signal"] = -1

        # ── Position carry — dedicated Numba kernel ──────────
        raw_arr   = df["raw_signal"].values.astype(np.int8)
        trend_arr = df["ma_trend"].values.astype(np.int8)

        if _NUMBA:
            df["position"] = _carry_momentum_position(raw_arr, trend_arr)
        else:
            position  = 0
            positions = []
            for i in range(len(raw_arr)):
                raw   = int(raw_arr[i])
                trend = int(trend_arr[i])
                if position == 1 and trend == -1:
                    position = 0
                elif position == -1 and trend == 1:
                    position = 0
                elif raw != 0 and position == 0:
                    position = raw
                positions.append(position)
            df["position"] = positions
        return df


# ============================================================
#  CROSS-SECTIONAL MOMENTUM (MULTI-ASSET RANKING)
# ============================================================

class CrossSectionalMomentum:
    """
    Ranks all assets by composite momentum score.
    Longs the top N%, shorts the bottom N%.
    This is how most quant funds implement momentum — 
    not by timing one asset but by rotating between many.
    """

    def __init__(self, params: MomentumParams):
        self.p = params

    def rank(self, all_indicators: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Parameters
        ----------
        all_indicators : {ticker: indicators_df} from MomentumIndicators.compute_all()

        Returns
        -------
        DataFrame with one row per asset showing rank, score, and signal
        """
        p = self.p

        # Get latest momentum score per asset
        rows = []
        for ticker, df in all_indicators.items():
            latest = df.dropna().iloc[-1] if not df.dropna().empty else None
            if latest is not None:
                rows.append({
                    "ticker":          ticker,
                    "momentum_score":  latest["momentum_score"],
                    "roc_short":       latest["roc_short"],
                    "roc_medium":      latest["roc_medium"],
                    "roc_long":        latest["roc_long"],
                    "rsi":             latest["rsi"],
                    "macd_trend":      latest["macd_trend"],
                    "ma_trend":        latest["ma_trend"],
                })

        if not rows:
            return pd.DataFrame()

        df_rank = pd.DataFrame(rows)
        df_rank = df_rank.sort_values("momentum_score", ascending=False).reset_index(drop=True)

        n         = len(df_rank)
        top_n     = max(1, int(n * p.cs_top_pct))
        bot_n     = max(1, int(n * p.cs_bot_pct))

        df_rank["cs_signal"] = 0
        df_rank.loc[:top_n - 1,       "cs_signal"] =  1   # Long top performers
        df_rank.loc[n - bot_n:,       "cs_signal"] = -1   # Short bottom performers
        df_rank["rank"] = df_rank.index + 1

        return df_rank


# ============================================================
#  MOMENTUM STRATEGY — MAIN CLASS
# ============================================================

class MomentumStrategy:
    """
    Full momentum strategy for single assets and cross-sectional ranking.

    Usage
    -----
    strategy = MomentumStrategy(prices, params)
    result   = strategy.run("AAPL")           # single asset
    cs       = strategy.run_cross_sectional() # rank all assets
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[MomentumParams] = None):
        self.prices   = prices
        self.params   = params or MomentumParams()
        self.indicator_engine = MomentumIndicators(self.params)
        self.signal_gen       = MomentumSignalGenerator(self.params)
        self.cs_engine        = CrossSectionalMomentum(self.params)

    # ----------------------------------------------------------
    def run(self, ticker: str) -> dict:
        """Single-asset momentum pipeline."""

        if ticker not in self.prices.columns:
            raise ValueError(f"{ticker} not in prices dataframe")

        prices     = self.prices[ticker]
        indicators = self.indicator_engine.compute_all(prices)
        signals    = self.signal_gen.generate(indicators)

        latest = signals.dropna().iloc[-1] if not signals.dropna().empty else None

        return {
            "ticker":          ticker,
            "indicators":      indicators,
            "signals":         signals,
            "position":        signals["position"],
            # BacktestEngine-compatible keys (so the walk-forward optimiser can
            # run momentum directly). For a single-name momentum trade the
            # "spread" is just the asset's own price series. Additive — existing
            # consumers (run_all, get_backtest_signals, main.run_momentum) read
            # other keys and are unaffected.
            "asset_y":         ticker,
            "asset_x":         "benchmark",
            "spread":          prices,
            "passed_filters":  True,
            "latest_signal":   int(latest["position"])        if latest is not None else 0,
            "latest_rsi":      round(latest["rsi"], 2)        if latest is not None else None,
            "latest_macd":     round(latest["macd_hist"], 4)  if latest is not None else None,
            "latest_score":    round(latest["momentum_score"], 4) if latest is not None else None,
        }

    # ----------------------------------------------------------
    def run_all(self) -> pd.DataFrame:
        """
        Runs single-asset momentum on every ticker.
        Returns summary table.
        """
        rows = []
        for ticker in self.prices.columns:
            result = self.run(ticker)
            latest = result["signals"].dropna()
            if latest.empty:
                continue
            latest = latest.iloc[-1]
            rows.append({
                "Ticker":         ticker,
                "Signal":         result["latest_signal"],
                "Momentum_Score": result["latest_score"],
                "RSI":            result["latest_rsi"],
                "MACD_Hist":      result["latest_macd"],
                "MA_Trend":       int(latest["ma_trend"]),
                "ROC_Short_%":    round(latest["roc_short"]  * 100, 2),
                "ROC_Medium_%":   round(latest["roc_medium"] * 100, 2),
                "ROC_Long_%":     round(latest["roc_long"]   * 100, 2),
                "ATR_%":          round(latest["atr_pct"]    * 100, 2),
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Momentum_Score", ascending=False).reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def run_cross_sectional_portfolio(self, bt_params) -> dict:
        """
        Backtest the LONG-ONLY top-tercile cross-sectional momentum portfolio —
        how momentum is actually traded (rotate across the ranked universe),
        not by timing one asset.

        Why this exists
        ---------------
        The single-asset run() on one ticker produces 1–5 trades over years, so
        its Sharpe is pure noise (one bad trade → −3). That noisy number is what
        used to reach the orchestrator and disable momentum. Evaluated as the
        portfolio it really is, momentum pools trades across the whole universe
        and its Sharpe becomes statistically meaningful (and positive).

        Faithful to the system's economics: composite momentum score (same
        0.5/0.3/0.2 long/medium/short weighting as run_cross_sectional), monthly
        rebalance into the top cs_top_pct equal-weighted, transaction+slippage
        cost on turnover, and the risk-free rate on any uninvested cash. Returns
        a BacktestEngine-shaped {equity_curve, report}.
        """
        p       = self.params
        prices  = self.prices
        rets    = prices.pct_change(fill_method=None)

        # Composite momentum score time series per asset (== ranking signal).
        # With skip_recent_days > 0 every window is measured to a point `skip`
        # bars back instead of to today (the 12-1 construction), so the
        # reversal-prone last month stops driving the ranking. Shifting the
        # score is strictly backward-looking — it uses LESS recent data, never
        # future data.
        score, warm = cs_momentum_score(prices, p)

        # Monthly rebalance into the top tercile; hold equal-weight until next.
        hold  = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        for d in prices.resample("ME").last().index:
            if d not in score.index or prices.index.get_loc(d) < warm:
                continue
            row = score.loc[d].dropna()
            if len(row) < 3:
                continue
            top = row.sort_values(ascending=False).head(
                max(1, int(len(row) * p.cs_top_pct))).index
            hold.loc[d:, :]   = 0.0
            hold.loc[d:, top] = 1.0 / len(top)

        held      = hold.shift(1).fillna(0.0)          # trade next day (no look-ahead)
        cost_rate = bt_params.transaction_cost_pct + bt_params.slippage_pct
        turnover  = hold.diff().abs().sum(axis=1)
        rf_daily  = (bt_params.risk_free_rate / bt_params.trading_days_per_year
                     if getattr(bt_params, "cash_interest", True) else 0.0)
        cash_w    = (1.0 - held.sum(axis=1)).clip(lower=0.0)

        port_ret = ((held * rets).sum(axis=1)
                    + cash_w * rf_daily
                    - turnover * cost_rate).fillna(0.0)

        eq  = bt_params.initial_capital * (1.0 + port_ret).cumprod()
        dd  = 1.0 - eq / eq.cummax()
        equity_curve = pd.DataFrame({"equity": eq.values, "drawdown": dd.values},
                                    index=pd.Index(prices.index, name="date"))

        report = self._portfolio_report(eq, port_ret, hold, bt_params)
        return {"equity_curve": equity_curve.reset_index(), "report": report,
                "asset_y": "momentum_xs", "asset_x": "portfolio"}

    @staticmethod
    def _portfolio_report(equity, daily_ret, hold, bt) -> dict:
        r = daily_ret.dropna()
        tpy = bt.trading_days_per_year
        if len(r) < 2 or equity.iloc[0] == 0:
            return {k: 0 for k in (
                "total_return_pct", "annual_return_pct", "sharpe_ratio",
                "sortino_ratio", "calmar_ratio", "max_drawdown_pct",
                "total_trades", "win_rate_pct", "avg_win", "avg_loss",
                "profit_factor", "avg_trade_duration", "avg_position_size",
                "final_capital")}
        total = equity.iloc[-1] / equity.iloc[0] - 1
        ann   = (1 + total) ** (tpy / len(equity)) - 1
        rf_d  = bt.risk_free_rate / tpy
        ex    = r - rf_d
        sharpe  = (ex.mean() / ex.std()) * np.sqrt(tpy) if ex.std() > 0 else 0.0
        down    = ex[ex < 0]
        sortino = (ex.mean() / down.std()) * np.sqrt(tpy) if len(down) and down.std() > 0 else 0.0
        maxdd   = float((1 - equity / equity.cummax()).max())
        calmar  = ann / maxdd if maxdd > 0 else 0.0
        # "trades" = monthly rebalances that changed the book; win rate over months
        rebal   = int((hold.diff().abs().sum(axis=1) > 1e-9).sum())
        m       = (1 + r).resample("ME").prod() - 1
        wins    = m[m > 0]
        losers  = m[m < 0]
        return {
            "total_return_pct":   round(total * 100, 2),
            "annual_return_pct":  round(ann * 100, 2),
            "sharpe_ratio":       round(sharpe, 3),
            "sortino_ratio":      round(sortino, 3),
            "calmar_ratio":       round(calmar, 3),
            "max_drawdown_pct":   round(maxdd * 100, 2),
            "total_trades":       rebal,
            "win_rate_pct":       round(len(wins) / len(m) * 100, 2) if len(m) else 0.0,
            "avg_win":            round(wins.mean() * 100, 2) if len(wins) else 0.0,
            "avg_loss":           round(losers.mean() * 100, 2) if len(losers) else 0.0,
            "profit_factor":      round(abs(wins.sum() / losers.sum()), 3) if losers.sum() != 0 else float("inf"),
            "avg_trade_duration": 21.0,
            "avg_position_size":  round(float(hold[hold > 0].mean().mean() or 0) * bt.initial_capital, 2),
            "final_capital":      round(float(equity.iloc[-1]), 2),
        }

    # ----------------------------------------------------------
    def run_cross_sectional(self) -> pd.DataFrame:
        """
        Ranks all assets by composite momentum score.
        Returns cross-sectional signal table.
        """
        all_indicators = {}
        for ticker in self.prices.columns:
            all_indicators[ticker] = self.indicator_engine.compute_all(self.prices[ticker])

        return self.cs_engine.rank(all_indicators)

    # ----------------------------------------------------------
    def get_backtest_signals(self, ticker: str) -> pd.Series:
        """Returns position series for BacktestEngine compatibility."""
        result = self.run(ticker)
        return result["signals"]["position"]
