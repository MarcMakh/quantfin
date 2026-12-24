"""
tail_risk_hedge.py
==================
Dynamic tail risk hedging and market beta neutralisation.

Two components in one module:

1. TAIL RISK HEDGE
   Systematically sizes a protective position (short the index or long
   vol proxy) that activates when the portfolio is most vulnerable.
   Bought cheaply in calm markets, pays off in crashes.

2. DYNAMIC BETA HEDGE
   Estimates the portfolio's current market beta in real time and
   computes an index short to neutralise it. Keeps the portfolio
   dollar-neutral even when individual strategy positions drift.

Why both together
-----------------
Beta hedging gives you day-to-day market neutrality.
Tail hedging gives you crash protection when beta estimation breaks down
(in a true crisis, estimated betas spike and the hedge itself becomes
insufficient — the tail hedge covers this gap).

Together they address the two ways a "market-neutral" portfolio fails:
  - Gradual beta drift   → covered by dynamic beta hedge
  - Sudden correlation spike → covered by tail hedge

Integration
-----------
Run AFTER all strategies have been allocated. The hedge module takes the
full portfolio's net exposure as input and outputs a hedge position that
the orchestrator adds to the final allocation as a risk overlay.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class TailRiskParams:

    # --- Beta estimation ---
    beta_window:          int   = 60      # Rolling window for beta estimation (days)
    beta_min_obs:         int   = 30      # Minimum observations to compute beta
    beta_target:          float = 0.0     # Target portfolio beta (0 = market neutral)
    beta_tolerance:       float = 0.10    # Only hedge if |beta - target| > this
    # Avoids over-trading the hedge for tiny beta drifts

    # --- Tail hedge sizing ---
    # The tail hedge is sized as a fraction of portfolio value
    # It is NOT constant — it scales with how cheap protection is
    # (measured by how low vol is currently)
    base_hedge_fraction:  float = 0.02    # Baseline: 2% of portfolio in protection
    max_hedge_fraction:   float = 0.08    # Never more than 8% of portfolio
    # In LOW_VOL: hedge is cheap → buy more. In HIGH_VOL: expensive → buy less.
    vol_scaling:          bool  = True    # Scale hedge size inversely with vol level

    # --- Trigger conditions for tail hedge ---
    # The tail hedge is "always on" at base size, but INCREASES when:
    activate_on_vol_crush:   bool  = True   # Vol has been low for a while (cheap insurance)
    activate_on_regime_shift:bool  = True   # Macro overlay signals regime shift
    activate_on_corr_spike:  bool  = True   # Cross-asset correlations spiking

    vol_crush_threshold:  float = 0.12    # Vol < 12%: market is very calm → buy protection
    corr_spike_threshold: float = 0.85    # Avg cross-asset corr > 85%: risk-on crowding

    # --- Hedge instrument proxy ---
    # Without options, we simulate the hedge using inverse price movements.
    # When you have API access, replace this with actual options/VIX exposure.
    # For now: SHORT the equal-weight portfolio index as the hedge instrument.
    hedge_instrument:     str   = "portfolio_index"  # or specific ticker like "QQQ"

    # --- Rebalance frequency ---
    beta_rebalance_days:  int   = 5       # Rebalance beta hedge every 5 days
    tail_rebalance_days:  int   = 21      # Review tail hedge monthly

    # --- Regimes ---
    # Tail hedge is ALWAYS active — no regime exclusion
    # Beta hedge: active in all regimes except UNKNOWN (no clear benchmark)
    beta_hedge_regimes: list = field(default_factory=lambda: [
        "MEAN_REVERTING", "LOW_VOL", "HIGH_VOL", "TRENDING"
    ])

    verbose: bool = False


# ============================================================
#  BETA ESTIMATOR
# ============================================================

class BetaEstimator:
    """
    Computes the rolling market beta of the portfolio using OLS regression
    of portfolio returns on benchmark (equal-weight index) returns.

    Beta > 0: portfolio moves with the market
    Beta < 0: portfolio moves against the market (already hedged)
    Beta = 0: market neutral

    The hedge size needed = (current_beta - target_beta) × portfolio_value
    expressed as a fraction of the portfolio to short the index.
    """

    def __init__(self, params: TailRiskParams):
        self.p = params

    def estimate(self, portfolio_returns: pd.Series,
                 benchmark_returns: pd.Series) -> pd.Series:
        """
        Compute rolling beta of portfolio vs benchmark.
        Returns a series of daily beta estimates.
        """
        p = self.p

        aligned = pd.DataFrame({
            "port":  portfolio_returns,
            "bench": benchmark_returns
        }).dropna()

        # Vectorised rolling OLS beta: beta = cov(port, bench) / var(bench)
        # Identical formula to the original loop — Cython-compiled in pandas.
        # min_periods ensures we match the original beta_min_obs guard.
        w       = p.beta_window
        min_obs = p.beta_min_obs
        cov_pb  = aligned["port"].rolling(w, min_periods=min_obs).cov(aligned["bench"])
        var_b   = aligned["bench"].rolling(w, min_periods=min_obs).var()
        betas_aligned = (cov_pb / var_b.replace(0, np.nan)).reindex(portfolio_returns.index)

        return betas_aligned.ffill().fillna(0)

    def hedge_ratio(self, current_beta: float) -> float:
        """
        Compute the fraction of portfolio to short the index
        to bring beta to target.

        Returns positive number = short this fraction of portfolio value.
        Returns 0 if within tolerance.
        """
        p = self.p
        beta_gap = current_beta - p.beta_target

        if abs(beta_gap) < p.beta_tolerance:
            return 0.0   # Within tolerance — don't trade

        return float(np.clip(beta_gap, -1.0, 1.0))


# ============================================================
#  TAIL HEDGE SIZER
# ============================================================

class TailHedgeSizer:
    """
    Determines how large the tail hedge position should be.

    The core insight: tail protection is cheapest when vol is low.
    Buy the most protection when it costs the least. Reduce when
    protection becomes expensive (high vol = already in crisis).

    Three conditions that INCREASE hedge size above base:
    1. Vol crush (market very calm = complacency = buy protection)
    2. Macro regime shift signal firing
    3. Cross-asset correlation spike (everyone in same trade = fragile)
    """

    def __init__(self, params: TailRiskParams):
        self.p = params

    def compute_size(self, current_vol:        float,
                          regime_shift_prob:   float = 0.0,
                          avg_cross_corr:      float = 0.5) -> dict:
        """
        Returns:
          hedge_fraction: float (fraction of portfolio to hedge)
          rationale:      dict (which conditions triggered)
        """
        p = self.p

        base      = p.base_hedge_fraction
        triggers  = {}
        addons    = 0.0

        # --- Vol scaling ---
        if p.vol_scaling and current_vol > 0:
            # Inverse vol scaling: when vol is 8% (low), scale = 1.5×
            # When vol is 25% (high), scale = 0.5×
            vol_scale = np.clip(
                p.vol_crush_threshold / max(current_vol, 0.01), 0.3, 2.0
            )
            base *= vol_scale
            triggers["vol_scale"] = round(vol_scale, 3)

        # --- Vol crush trigger ---
        if p.activate_on_vol_crush and current_vol < p.vol_crush_threshold:
            addon = p.base_hedge_fraction * 0.5
            addons += addon
            triggers["vol_crush"] = round(addon, 4)

        # --- Regime shift trigger ---
        if p.activate_on_regime_shift and regime_shift_prob > 0.5:
            addon = p.base_hedge_fraction * regime_shift_prob
            addons += addon
            triggers["regime_shift"] = round(addon, 4)

        # --- Correlation spike trigger ---
        if p.activate_on_corr_spike and avg_cross_corr > p.corr_spike_threshold:
            addon = p.base_hedge_fraction * 0.5
            addons += addon
            triggers["corr_spike"] = round(addon, 4)

        total = np.clip(base + addons, 0.0, p.max_hedge_fraction)

        return {
            "hedge_fraction": round(float(total), 4),
            "base":           round(float(base),  4),
            "addons":         round(float(addons), 4),
            "triggers":       triggers,
        }


# ============================================================
#  HEDGE POSITION BUILDER
# ============================================================

class HedgePositionBuilder:
    """
    Converts hedge fractions into actual position signals that the
    BacktestEngine can simulate.

    The "hedge position" is a short of the equal-weight portfolio index.
    In a real implementation this would be a short of QQQ/SPY futures
    or a long of VIX calls. Here we simulate by shorting the portfolio
    average.

    Position = -1 × hedge_fraction (short)
    The BacktestEngine will then compute P&L as:
        pnl = -1 × portfolio_return × hedge_fraction × capital
    """

    def __init__(self, params: TailRiskParams):
        self.p = params

    def build_beta_hedge(self, prices:          pd.DataFrame,
                              portfolio_rets:   pd.Series) -> pd.DataFrame:
        """
        Build the dynamic beta hedge signal series.
        Returns a DataFrame with columns: hedge_ratio, beta, signal
        """
        p = self.p

        # Equal-weight benchmark
        benchmark_rets = prices.pct_change(
            fill_method=None
        ).mean(axis=1).fillna(0)

        estimator = BetaEstimator(p)
        beta_series = estimator.estimate(portfolio_rets, benchmark_rets)

        # Convert to hedge ratio — one rebalance every beta_rebalance_days
        hedge_signal = pd.Series(0.0, index=prices.index)
        last_rebal   = None

        for i, date in enumerate(prices.index):
            if last_rebal is not None:
                days_since = (date - last_rebal).days
                if days_since < p.beta_rebalance_days:
                    hedge_signal.iloc[i] = hedge_signal.iloc[i-1]
                    continue

            current_beta = float(beta_series.loc[date]) if date in beta_series.index else 0.0
            hr = estimator.hedge_ratio(current_beta)
            hedge_signal.iloc[i] = -hr   # negative = short
            last_rebal = date

        return pd.DataFrame({
            "hedge_signal": hedge_signal,
            "beta":         beta_series.reindex(prices.index).fillna(0),
        })

    def build_tail_hedge(self, prices:            pd.DataFrame,
                              regime_shift_prob:  pd.Series = None,
                              cross_corr:         pd.Series = None) -> pd.DataFrame:
        """
        Build the tail hedge signal series (always short a fraction
        of the portfolio index as protection).
        """
        p      = self.p
        sizer  = TailHedgeSizer(p)

        # Rolling 21-day vol of equal-weight portfolio
        port_rets = prices.pct_change(fill_method=None).mean(axis=1).fillna(0)
        roll_vol  = port_rets.rolling(21).std() * np.sqrt(252)

        if regime_shift_prob is None:
            regime_shift_prob = pd.Series(0.0, index=prices.index)
        if cross_corr is None:
            cross_corr = pd.Series(0.5, index=prices.index)

        hedge_fractions = pd.Series(0.0, index=prices.index)
        last_rebal      = None

        for i, date in enumerate(prices.index):
            if last_rebal is not None:
                days_since = (date - last_rebal).days
                if days_since < p.tail_rebalance_days:
                    hedge_fractions.iloc[i] = hedge_fractions.iloc[i-1]
                    continue

            current_vol  = float(roll_vol.loc[date]) if date in roll_vol.index else 0.15
            reg_shift    = float(regime_shift_prob.loc[date]) \
                           if date in regime_shift_prob.index else 0.0
            avg_corr     = float(cross_corr.loc[date]) \
                           if date in cross_corr.index else 0.5

            size_result = sizer.compute_size(
                current_vol      = current_vol,
                regime_shift_prob= reg_shift,
                avg_cross_corr   = avg_corr,
            )

            hedge_fractions.iloc[i] = -size_result["hedge_fraction"]  # short
            last_rebal = date

        return pd.DataFrame({
            "tail_hedge_signal": hedge_fractions,
            "roll_vol":          roll_vol.reindex(prices.index).fillna(0),
        })


# ============================================================
#  MAIN CLASS
# ============================================================

class TailRiskHedge:
    """
    Main entry point. Computes both the beta hedge and tail hedge
    and returns a combined hedge overlay.

    Usage
    -----
    hedge = TailRiskHedge(prices, TailRiskParams())

    # Run with optional macro overlay inputs
    result = hedge.run(
        portfolio_returns   = portfolio_equity_curve.pct_change(),
        regime_shift_prob   = macro_result.get("regime_shift_series"),
    )

    # The result contains:
    #   beta_hedge_signal:  pd.Series (-1 to 0, short index to neutralise beta)
    #   tail_hedge_signal:  pd.Series (-max_fraction to 0, always-on protection)
    #   combined_signal:    pd.Series (sum of both)
    #   current_beta:       float
    #   current_hedge_size: float
    #   report:             dict of metrics
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[TailRiskParams] = None):
        self.prices  = prices
        self.p       = params or TailRiskParams()
        self.builder = HedgePositionBuilder(self.p)
        self._result: dict = {}

    # ----------------------------------------------------------
    def run(self,
            portfolio_returns:  Optional[pd.Series] = None,
            regime_shift_prob:  Optional[pd.Series] = None,
            cross_corr:         Optional[pd.Series] = None) -> dict:
        """
        Compute full hedge overlay.
        """
        prices = self.prices
        p      = self.p

        # Fall back to equal-weight portfolio returns if not provided
        if portfolio_returns is None:
            portfolio_returns = prices.pct_change(
                fill_method=None
            ).mean(axis=1).fillna(0)

        # Build hedge signals
        beta_df = self.builder.build_beta_hedge(prices, portfolio_returns)
        tail_df = self.builder.build_tail_hedge(prices, regime_shift_prob, cross_corr)

        beta_signal = beta_df["hedge_signal"]
        tail_signal = tail_df["tail_hedge_signal"]

        # Combined: clip total short to -50% of portfolio (never over-hedge)
        combined = (beta_signal + tail_signal).clip(-0.50, 0.0)

        # Current state
        current_beta  = float(beta_df["beta"].iloc[-1])  if not beta_df.empty  else 0.0
        current_hedge = float(combined.iloc[-1])          if not combined.empty else 0.0
        current_vol   = float(tail_df["roll_vol"].iloc[-1]) if not tail_df.empty else 0.0

        # Metrics
        total_hedge_days = (combined.abs() > 0.001).sum()
        avg_hedge_size   = float(combined[combined < 0].mean()) if (combined < 0).any() else 0.0

        if p.verbose:
            print(f"\n  [TailHedge] Current beta:       {current_beta:+.3f}")
            print(f"  [TailHedge] Beta hedge signal:  {float(beta_signal.iloc[-1]):+.3f}")
            print(f"  [TailHedge] Tail hedge signal:  {float(tail_signal.iloc[-1]):+.3f}")
            print(f"  [TailHedge] Combined hedge:     {current_hedge:+.3f}")
            print(f"  [TailHedge] Current portfolio vol: {current_vol:.1%}")

        self._result = {
            "beta_hedge_signal":    beta_signal,
            "tail_hedge_signal":    tail_signal,
            "combined_signal":      combined,
            "beta_series":          beta_df["beta"],
            "vol_series":           tail_df["roll_vol"],
            "current_beta":         round(current_beta,  4),
            "current_hedge_size":   round(current_hedge, 4),
            "current_vol":          round(current_vol,   4),
            "report": {
                "total_hedge_days":   int(total_hedge_days),
                "avg_hedge_size":     round(avg_hedge_size, 4),
                "pct_time_hedged":    round(total_hedge_days / max(len(combined), 1), 4),
                "max_hedge":          round(float(combined.min()), 4),
                "current_beta":       round(current_beta,  4),
                "current_hedge_size": round(current_hedge, 4),
            }
        }

        return self._result

    # ----------------------------------------------------------
    def get_backtest_signals(self, use_combined: bool = True) -> pd.Series:
        """
        Returns the hedge signal as a position series for BacktestEngine.
        Negative values indicate short positions in the portfolio index.
        """
        if not self._result:
            self.run()
        key = "combined_signal" if use_combined else "tail_hedge_signal"
        return self._result.get(key, pd.Series(0, index=self.prices.index))

    # ----------------------------------------------------------
    @property
    def current_beta(self) -> float:
        return self._result.get("current_beta", 0.0)

    @property
    def is_hedged(self) -> bool:
        return abs(self.current_beta) < self.p.beta_tolerance
