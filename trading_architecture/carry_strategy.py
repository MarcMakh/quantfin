"""
carry_strategy.py
=================
A carry strategy that earns the yield difference between assets by going
long high-carry assets and short low-carry (or negative-carry) assets.

Concept — What is "carry"?
--------------------------
Carry is what you earn (or pay) simply by holding an asset, independent
of any price change. It comes in several forms:

  - Bond carry:     coupon yield minus financing cost. TLT pays a coupon.
  - Equity carry:   dividend yield minus risk-free rate. XLF, QQQ pay dividends.
  - Gold carry:     storage cost (negative carry — you pay to hold it).
  - Volatility carry: option premium decay (short vol earns carry).

The carry strategy goes long assets with the highest net carry and short
assets with the lowest (most negative) carry. It earns the carry spread
as long as asset prices don't move against you.

Why it works
------------
Carry strategies have one of the longest track records in finance —
documented in currencies, bonds, equities, and commodities going back
to the 1970s. The core insight: investors require compensation for
holding assets that pay nothing (or cost money to hold). The carry
premium is a genuine risk premium, not an arbitrage — it occasionally
suffers drawdowns (carry unwinds) when risk appetite collapses.

Carry works BEST in:   LOW_VOL, MEAN_REVERTING regimes
Carry breaks down in:  HIGH_VOL, TRENDING (carry unwind events)

Implementation for your universe
---------------------------------
Carry is ranked from a CURATED PRIORS TABLE of income yields (dividend /
coupon yield; negative for storage-cost assets). Tickers absent from the
table are INELIGIBLE — they never receive a silent default prior.

2026-07-19 fix (the SLV incident)
---------------------------------
The original estimator blended priors with a price-based "carry residual"
(trailing 252-day return minus 0.3 × 60-day momentum). For zero-yield
assets that residual is just 12-month momentum, and the momentum
adjustment INVERTED during crashes (subtracting negative momentum ADDS
to the score) — so SLV, a negative-carry asset missing from the priors
table (silent +1% default), ranked top-2 on its year-old rally while
51% off its high, and the 20%-weight reconciliation averaged down into
the crash. Fixes:
  1. restrict_to_priors — no prior, no ranking (SHY/UUP/VXX excluded:
     cash proxies / negative-roll vol product, not income carry).
  2. Full-universe priors with correct signs (SLV/GLD negative → they
     can rank only as SHORT candidates, which the long-only policy drops).
  3. prior_weight=1.0 — the price residual is OFF until real dividend
     data exists (re-enable by lowering prior_weight in config.CARRY).
  4. momentum_clamp — the crowding discount only ever penalises hot
     rallies (clips momentum at 0), never rewards crashes.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class CarryParams:

    # --- Carry estimation ---
    carry_window:           int   = 252    # 1-year window for carry estimation
    dividend_lookback:      int   = 252    # Window for inferring dividends from prices
    risk_free_rate:         float = 0.05   # Annual risk-free rate (T-bill yield)

    # Weight on the curated priors vs the price-based residual estimator.
    # 1.0 = priors only (default since 2026-07-19 — the residual is
    # 12-month momentum in disguise for zero-yield assets).
    prior_weight:           float = 1.0
    # Tickers absent from carry_priors are ineligible for ranking.
    # False restores the legacy silent default prior (prior_default).
    restrict_to_priors:     bool  = True
    prior_default:          float = 0.01   # legacy fallback, only if restrict off
    # Crowding discount can only penalise positive momentum, never
    # reward a crash (clips 60d momentum at 0 before subtracting).
    momentum_clamp:         bool  = True

    # --- Curated carry priors (annual income yield, approximate
    # long-run levels; negative = you pay to hold). This table IS the
    # carry eligibility list under restrict_to_priors. Deliberately
    # excluded: SHY & UUP (cash proxies — their "carry" is the risk-free
    # rate the account already earns) and VXX (negative roll yield, the
    # volatility strategy's domain). Replace with live dividend/yield
    # data when an income API exists.
    carry_priors: dict = field(default_factory=lambda: {
        # Bonds
        "TLT":   0.043,    # long-bond coupon yield
        "IEF":   0.040,    # 7-10yr coupon yield
        # Indices
        "SP500": 0.015,    # legacy name used by the offline test data
        "SPY":   0.013,
        "DIA":   0.017,
        "IWM":   0.012,
        "QQQ":   0.006,
        # Sector ETFs
        "XLK":   0.007,
        "XLF":   0.020,
        "XLE":   0.032,
        "XLV":   0.016,
        "XLI":   0.015,
        "XLU":   0.030,
        "XLP":   0.026,
        "XLY":   0.008,
        "XLB":   0.019,
        "XLRE":  0.035,
        # Large caps
        "AAPL":  0.005,
        "MSFT":  0.007,
        "NVDA":  0.000,
        "META":  0.004,
        "GOOGL": 0.004,
        "AMZN":  0.000,
        "JPM":   0.022,
        "BAC":   0.026,
        "GS":    0.023,
        "MS":    0.033,
        "XOM":   0.034,
        "CVX":   0.042,
        "JNJ":   0.030,
        "UNH":   0.015,
        "PFE":   0.055,    # highest yield in universe — note dividend-trap
                           # risk; priors can't see payout sustainability
        # Commodities — negative carry (storage/expense, no income).
        # Kept in the table so they rank BOTTOM (short candidates the
        # long-only policy drops) instead of being silently defaulted.
        "GLD":  -0.004,
        "SLV":  -0.005,
    })

    # --- Signal construction ---
    carry_rank_window:      int   = 21     # Smooth carry estimate over N days
    momentum_adjustment:    bool  = True   # Subtract recent momentum to avoid crowded carries
    momentum_window:        int   = 60     # Window for momentum adjustment
    momentum_weight:        float = 0.30   # How much to discount carry for momentum crowding

    # --- Portfolio construction ---
    n_long:          int   = 2      # Number of assets to go long (highest carry)
    n_short:         int   = 1      # Number of assets to go short (lowest carry)
    # Note: shorting TLT (a bond ETF) means going short bonds (expressing
    # rising rate view), which has carry implications of its own.

    # --- Entry / exit ---
    min_carry_spread:  float = 0.005  # Minimum carry differential to trade (0.5% p.a.)
    # Below this the carry doesn't justify the transaction cost

    rebalance_window:  int   = 21     # Rebalance every N days
    # Daily rebalancing incurs too much cost; monthly is standard for carry

    # --- Risk ---
    capital_per_trade:   float = 0.10
    max_position_size:   float = 0.30  # No single position > 30% of capital
    use_vol_targeting:   bool  = True
    vol_target_pct:      float = 0.008  # Slightly lower than MR — carry is slow

    # --- Regimes ---
    allowed_regimes: list = field(default_factory=lambda: [
        "MEAN_REVERTING", "LOW_VOL"
    ])

    verbose: bool = False


# ============================================================
#  CARRY ESTIMATOR
# ============================================================

class CarryEstimator:
    """
    Estimates the carry for each asset from the curated priors table
    (CarryParams.carry_priors). Tickers absent from the table are
    ineligible under restrict_to_priors.

    A price-based residual estimator (annualised return unexplained by
    momentum) still exists but is OFF by default (prior_weight=1.0):
    for zero-yield assets the residual is trailing-year momentum, not
    income — see the 2026-07-19 fix note in the module docstring.

    Once you have a live API, replace the priors with actual
    dividend/yield data — it will be significantly more accurate.
    """

    def __init__(self, params: CarryParams):
        self.p = params

    def estimate(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a DataFrame of carry estimates (annualised %) per asset
        with the same index as prices.
        """
        p      = self.p
        carry  = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)

        for ticker in prices.columns:
            price_series = prices[ticker].dropna()

            if ticker not in p.carry_priors:
                if p.restrict_to_priors:
                    # No known income character → ineligible. Column stays
                    # NaN and the signal generator drops it from ranking.
                    continue
                prior = p.prior_default
            else:
                prior = p.carry_priors[ticker]

            # Price-based carry residual: rolling annualised return minus
            # a crowding discount. Off by default (prior_weight=1.0) —
            # for zero-yield assets this residual is trailing-year
            # momentum, not income.
            annual_ret = price_series.pct_change(
                p.carry_window
            ).rolling(p.carry_rank_window).mean()

            momentum = price_series.pct_change(
                p.momentum_window
            ) if p.momentum_adjustment else pd.Series(0, index=price_series.index)
            if p.momentum_clamp:
                # Discount crowded rallies only — a falling price must
                # never INCREASE the carry estimate.
                momentum = momentum.clip(lower=0.0)

            price_carry = (annual_ret - momentum * p.momentum_weight).fillna(0)

            blended = prior * p.prior_weight + price_carry * (1.0 - p.prior_weight)

            carry[ticker] = blended.reindex(prices.index)

        return carry.astype(float)


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class CarrySignalGenerator:
    """
    Ranks assets by carry and generates long/short signals.

    Rebalances on a rolling basis (every rebalance_window days) rather
    than daily — carry is a slow-moving signal and over-trading destroys
    the edge through transaction costs.
    """

    def __init__(self, params: CarryParams):
        self.p = params

    def generate(self, carry_df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a signals DataFrame with one column per asset.
        +1 = long this asset (high carry)
        -1 = short this asset (low/negative carry)
         0 = no position
        """
        p        = self.p
        signals  = pd.DataFrame(0.0, index=carry_df.index, columns=carry_df.columns)
        last_rebal = None

        for i, date in enumerate(carry_df.index):
            # Only rebalance every N days
            if last_rebal is not None:
                days_since = (date - last_rebal).days
                if days_since < p.rebalance_window:
                    signals.iloc[i] = signals.iloc[i-1]  # carry forward
                    continue

            # Get current carry estimates
            current_carry = carry_df.loc[date].dropna()
            if len(current_carry) < p.n_long + p.n_short:
                continue

            # Check minimum spread condition
            carry_spread = current_carry.max() - current_carry.min()
            if carry_spread < p.min_carry_spread:
                # Spread too small — not worth trading
                signals.iloc[i] = 0
                last_rebal = date
                continue

            # Rank and assign
            ranked = current_carry.rank(ascending=False)
            new_signal = pd.Series(0.0, index=carry_df.columns)

            # Long top N (highest carry)
            long_assets  = ranked[ranked <= p.n_long].index
            # Short bottom N (lowest carry)
            short_assets = ranked[ranked > (len(ranked) - p.n_short)].index

            new_signal[long_assets]  =  1.0
            new_signal[short_assets] = -1.0

            signals.iloc[i] = new_signal
            last_rebal = date

        return signals


# ============================================================
#  MAIN STRATEGY CLASS
# ============================================================

class CarryStrategy:
    """
    Full carry strategy. Estimates carry for each asset, ranks them,
    and generates long/short signals for the top/bottom N assets.

    Interface is consistent with other strategies — run_all() returns
    a summary DataFrame, and individual results are compatible with
    BacktestEngine.

    Usage
    -----
    strategy = CarryStrategy(prices, CarryParams())
    result   = strategy.run("TLT")    # single asset (as spread vs benchmark)
    summary  = strategy.run_all()     # full portfolio summary
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[CarryParams] = None):
        self.prices    = prices
        self.p         = params or CarryParams()
        self.estimator = CarryEstimator(self.p)
        self.sig_gen   = CarrySignalGenerator(self.p)
        self._carry_df: Optional[pd.DataFrame] = None
        self._signals:  Optional[pd.DataFrame] = None

    # ----------------------------------------------------------
    def _ensure_signals(self):
        if self._signals is not None:
            return
        self._carry_df = self.estimator.estimate(self.prices)
        self._signals  = self.sig_gen.generate(self._carry_df)

    # ----------------------------------------------------------
    def run_all(self) -> pd.DataFrame:
        """
        Return a summary of current carry estimates and positions.
        """
        self._ensure_signals()

        rows = []
        for ticker in self.prices.columns:
            latest_carry  = float(self._carry_df[ticker].dropna().iloc[-1]) \
                            if not self._carry_df[ticker].dropna().empty else 0.0
            latest_signal = float(self._signals[ticker].iloc[-1]) \
                            if not self._signals[ticker].empty else 0.0
            prior         = self.p.carry_priors.get(ticker, 0.0)

            rows.append({
                "Ticker":         ticker,
                "Carry_Prior_%":  round(prior * 100, 2),
                "Carry_Est_%":    round(latest_carry * 100, 2),
                "Signal":         int(latest_signal),
                "Direction":      "LONG" if latest_signal > 0 else
                                  ("SHORT" if latest_signal < 0 else "FLAT"),
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Carry_Est_%", ascending=False)
        return df

    # ----------------------------------------------------------
    def run(self, ticker: str) -> dict:
        """
        Return a BacktestEngine-compatible result for a single ticker.
        The "spread" here is the asset price itself (we trade outright,
        not a pair). The signal is the carry ranking signal.
        """
        self._ensure_signals()

        if ticker not in self.prices.columns:
            return {"passed_filters": False, "reason": f"{ticker} not in prices"}

        signal_col = self._signals[ticker].reindex(self.prices.index).fillna(0)
        price_col  = self.prices[ticker]

        signals_df = pd.DataFrame({
            "position":   signal_col,
            "zscore":     self._carry_df[ticker].reindex(self.prices.index).fillna(0),
            "regime_ok":  True,
            "raw_signal": signal_col,
        }, index=self.prices.index)

        latest_carry = float(self._carry_df[ticker].dropna().iloc[-1]) \
                       if not self._carry_df[ticker].dropna().empty else 0.0
        passed = abs(latest_carry) > self.p.min_carry_spread

        return {
            "asset_y":        ticker,
            "asset_x":        "carry_benchmark",
            "spread":         price_col,
            "signals":        signals_df,
            "passed_filters": passed,
            "current_carry":  latest_carry,
            "carry_prior":    self.p.carry_priors.get(ticker, 0.0),
        }

    # ----------------------------------------------------------
    def get_backtest_signals(self, ticker: str) -> pd.Series:
        self._ensure_signals()
        if ticker not in self._signals.columns:
            return pd.Series(0, index=self.prices.index)
        return self._signals[ticker].reindex(self.prices.index).fillna(0)

    # ----------------------------------------------------------
    @property
    def carry_dataframe(self) -> pd.DataFrame:
        self._ensure_signals()
        return self._carry_df
