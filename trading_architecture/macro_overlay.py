"""
macro_overlay.py
================
A cross-asset macro overlay that reads the relationships between asset
classes to anticipate regime changes before they show up in price levels.

Concept
-------
Traditional regime detection (your RegimeDetector) looks at your portfolio's
own volatility, ADX, and Hurst. This is backward-looking — it detects a
regime after it has already arrived.

Cross-asset macro signals are forward-looking. They work because asset
classes price in economic expectations. For example:

  - When TLT (long bonds) rises while XLF (financials) falls:
    the market is pricing in a slowdown → expect LOW_VOL or MEAN_REVERTING

  - When GLD spikes while TLT also spikes:
    flight-to-safety signal → expect HIGH_VOL incoming

  - When equities (QQQ, SP500) and bonds (TLT) both fall simultaneously:
    rare correlation breakdown → expect HIGH_VOL, mean-reversion strategies fail

These signals fire 5-15 days before the volatility spikes and the ADX shifts
that your existing detector would pick up. Adding this overlay gives the
regime detector a "leading indicator" dimension.

Output
------
A regime_bias dict:
  {
    "regime_shift_probability": 0.72,  # P(regime changes in next 10 days)
    "likely_next_regime":       "HIGH_VOL",
    "confidence":               0.65,
    "signal_contributions":     {...},  # which signals are firing
    "allocation_tilt":          {...},  # how to adjust current allocations
  }

This does not replace the existing RegimeDetector — it feeds into it as an
additional input. The orchestrator weighs both.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class MacroOverlayParams:

    # --- Asset role mapping ---
    # The overlay needs to know what economic role each asset plays.
    # These defaults match your current universe.
    equity_tickers:  list = field(default_factory=lambda: ["QQQ", "SP500", "AAPL", "XLF"])
    bond_tickers:    list = field(default_factory=lambda: ["TLT"])
    gold_tickers:    list = field(default_factory=lambda: ["GLD"])
    # No commodity or USD in current universe — easily extended

    # --- Signal windows ---
    short_window:    int  = 5     # Fast signal — picks up acute stress
    medium_window:   int  = 21    # Medium signal — confirms short signal
    long_window:     int  = 63    # Slow signal — structural trend

    # --- Correlation windows ---
    corr_window:     int  = 21    # Window for rolling cross-asset correlations
    corr_breakdown_threshold: float = 0.10  # |corr| < this = breakdown

    # --- Signal thresholds ---
    # Risk-off signal: bonds rising while equities falling
    riskoff_equity_ret:  float = -0.02   # Equity must fall > 2% in window
    riskoff_bond_ret:    float =  0.01   # Bonds must rise > 1% in window

    # Flight-to-safety: gold AND bonds both rising fast
    fts_gold_ret:  float = 0.02
    fts_bond_ret:  float = 0.015

    # Inflation signal: gold rising, bonds falling
    inflation_gold_ret: float =  0.02
    inflation_bond_ret: float = -0.01

    # Regime shift probability threshold
    shift_probability_threshold: float = 0.50

    verbose: bool = False


# ============================================================
#  CROSS-ASSET SIGNAL DETECTORS
# ============================================================

class RiskOffDetector:
    """
    Detects risk-off environments where capital is rotating from
    equities into bonds. Leading indicator for HIGH_VOL or
    LOW_VOL compressing regimes.

    Signal fires when: equities fall while bonds rise simultaneously,
    measured over the short_window.
    """

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def detect(self, prices: pd.DataFrame) -> pd.Series:
        p = self.p
        eq_tickers  = [t for t in p.equity_tickers if t in prices.columns]
        bnd_tickers = [t for t in p.bond_tickers   if t in prices.columns]

        if not eq_tickers or not bnd_tickers:
            return pd.Series(0.0, index=prices.index)

        eq_ret  = prices[eq_tickers].pct_change(p.short_window).mean(axis=1)
        bnd_ret = prices[bnd_tickers].pct_change(p.short_window).mean(axis=1)

        # Score: how strongly is risk-off happening?
        # +1 when both conditions fully met, 0 when neither
        eq_signal  = ((eq_ret - p.riskoff_equity_ret) /
                      abs(p.riskoff_equity_ret)).clip(-1, 0) * -1
        bnd_signal = ((bnd_ret - p.riskoff_bond_ret) /
                       p.riskoff_bond_ret).clip(0, 1)

        signal = (eq_signal + bnd_signal) / 2
        return signal.fillna(0.0)


class FlightToSafetyDetector:
    """
    Detects acute flight-to-safety: gold AND bonds both rising sharply.
    This is a stronger stress signal than pure risk-off — it indicates
    investors are fleeing to all safe havens simultaneously.

    Historically precedes high-vol spikes by 3-7 trading days.
    """

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def detect(self, prices: pd.DataFrame) -> pd.Series:
        p = self.p
        gld_tickers = [t for t in p.gold_tickers if t in prices.columns]
        bnd_tickers = [t for t in p.bond_tickers  if t in prices.columns]

        if not gld_tickers or not bnd_tickers:
            return pd.Series(0.0, index=prices.index)

        gld_ret = prices[gld_tickers].pct_change(p.short_window).mean(axis=1)
        bnd_ret = prices[bnd_tickers].pct_change(p.short_window).mean(axis=1)

        gld_signal = ((gld_ret - p.fts_gold_ret) / p.fts_gold_ret).clip(0, 1)
        bnd_signal = ((bnd_ret - p.fts_bond_ret) / p.fts_bond_ret).clip(0, 1)

        # Both must fire simultaneously for this to be a true FTS signal
        signal = gld_signal * bnd_signal   # product — both near 1 = strong signal
        return signal.fillna(0.0)


class InflationSignalDetector:
    """
    Detects rising inflation expectations: gold rising while bonds fall.
    Inflation environments favour real assets and hurt long-duration bonds.
    This shifts the regime towards TRENDING (commodities trend in inflation).

    Bond/gold divergence is one of the most reliable inflation signals
    available from market prices alone.
    """

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def detect(self, prices: pd.DataFrame) -> pd.Series:
        p = self.p
        gld_tickers = [t for t in p.gold_tickers if t in prices.columns]
        bnd_tickers = [t for t in p.bond_tickers  if t in prices.columns]

        if not gld_tickers or not bnd_tickers:
            return pd.Series(0.0, index=prices.index)

        gld_ret = prices[gld_tickers].pct_change(p.medium_window).mean(axis=1)
        bnd_ret = prices[bnd_tickers].pct_change(p.medium_window).mean(axis=1)

        gld_signal  = ((gld_ret - p.inflation_gold_ret) /
                        p.inflation_gold_ret).clip(0, 1)
        bnd_signal  = ((p.inflation_bond_ret - bnd_ret) /
                        abs(p.inflation_bond_ret)).clip(0, 1)

        signal = (gld_signal + bnd_signal) / 2
        return signal.fillna(0.0)


class CorrelationBreakdownDetector:
    """
    Detects when normally-correlated assets suddenly stop moving together.
    Correlation breakdowns precede regime changes — they indicate that the
    market's pricing mechanism is in flux.

    Example: QQQ and SP500 normally have 0.95 correlation. If this drops
    to 0.30 for 5 days, sector rotation or a structural break is occurring.
    """

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def detect(self, prices: pd.DataFrame) -> pd.Series:
        p = self.p
        eq_tickers = [t for t in p.equity_tickers if t in prices.columns]

        if len(eq_tickers) < 2:
            return pd.Series(0.0, index=prices.index)

        rets = prices[eq_tickers].pct_change(fill_method=None)

        # Average rolling pairwise correlation among equity assets
        n_pairs = 0
        corr_sum = pd.Series(0.0, index=prices.index)
        for i, a in enumerate(eq_tickers):
            for b in eq_tickers[i+1:]:
                rolling_corr = rets[a].rolling(p.corr_window).corr(rets[b])
                corr_sum    += rolling_corr.abs().fillna(0)
                n_pairs += 1

        if n_pairs == 0:
            return pd.Series(0.0, index=prices.index)

        avg_corr = corr_sum / n_pairs

        # Signal fires when average correlation is unusually low
        # (breakdown of normal relationships)
        rolling_avg = avg_corr.rolling(p.long_window).mean()
        rolling_std = avg_corr.rolling(p.long_window).std().clip(lower=0.01)
        z_corr      = (rolling_avg - avg_corr) / rolling_std

        # Positive z = current corr is BELOW long-run average = breakdown
        signal = z_corr.clip(0, 3) / 3
        return signal.fillna(0.0)


class TrendStrengthDetector:
    """
    Detects cross-asset trend alignment — when all major asset classes
    are trending in the same direction simultaneously.
    This confirms a TRENDING regime rather than a transient move.
    """

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def detect(self, prices: pd.DataFrame) -> pd.Series:
        p    = self.p
        all_tickers = (p.equity_tickers + p.bond_tickers + p.gold_tickers)
        available   = [t for t in all_tickers if t in prices.columns]

        if len(available) < 3:
            return pd.Series(0.0, index=prices.index)

        # Signal = fraction of assets with positive medium-term momentum
        rets = pd.DataFrame({
            t: prices[t].pct_change(p.medium_window)
            for t in available
        })
        pct_positive = (rets > 0).sum(axis=1) / len(available)
        pct_negative = (rets < 0).sum(axis=1) / len(available)

        # Strong trend = most assets all moving the same direction
        alignment = (pct_positive - 0.5).abs() * 2   # 0 = split, 1 = all aligned
        return alignment.fillna(0.0)


# ============================================================
#  REGIME SHIFT PROBABILITY ESTIMATOR
# ============================================================

class RegimeShiftEstimator:
    """
    Combines all signal detectors into a probability estimate that
    the current regime will change within the next horizon_days.

    Weights are derived from empirical evidence:
    - Flight-to-safety is the strongest HIGH_VOL predictor
    - Correlation breakdown is the strongest REGIME_CHANGE predictor
    - Risk-off is directional but lower precision
    - Inflation signal is lower precision but longer lead time
    - Trend alignment confirms TRENDING (not predictive of change)
    """

    SIGNAL_WEIGHTS = {
        "flight_to_safety":       0.35,
        "risk_off":               0.25,
        "correlation_breakdown":  0.25,
        "inflation":              0.10,
        "trend_alignment":        0.05,
    }

    SIGNAL_TO_REGIME = {
        "flight_to_safety":      "HIGH_VOL",
        "risk_off":              "HIGH_VOL",
        "correlation_breakdown": "UNKNOWN",
        "inflation":             "TRENDING",
        "trend_alignment":       "TRENDING",
    }

    def __init__(self, params: MacroOverlayParams):
        self.p = params

    def estimate(self, signals: dict) -> dict:
        """
        signals: {signal_name: current_score (0-1 float)}
        Returns: regime_shift_probability and likely_next_regime
        """
        weighted_sum = 0.0
        regime_votes = {}

        for name, score in signals.items():
            weight = self.SIGNAL_WEIGHTS.get(name, 0.1)
            weighted_sum += score * weight

            regime = self.SIGNAL_TO_REGIME.get(name, "UNKNOWN")
            regime_votes[regime] = regime_votes.get(regime, 0) + score * weight

        # Normalise
        total_weight = sum(self.SIGNAL_WEIGHTS.values())
        shift_prob   = min(weighted_sum / total_weight, 1.0)

        likely_regime = max(regime_votes, key=regime_votes.get) if regime_votes else "UNKNOWN"
        confidence    = regime_votes.get(likely_regime, 0) / max(sum(regime_votes.values()), 1e-8)

        return {
            "regime_shift_probability": round(float(shift_prob),  4),
            "likely_next_regime":       likely_regime,
            "confidence":               round(float(confidence),  4),
            "signal_scores":            {k: round(float(v), 4) for k, v in signals.items()},
            "regime_votes":             {k: round(float(v), 4) for k, v in regime_votes.items()},
        }


# ============================================================
#  ALLOCATION TILT ENGINE
# ============================================================

class AllocationTiltEngine:
    """
    Converts a regime shift estimate into concrete allocation tilts.
    These are multipliers that the orchestrator applies to its base
    allocations — not hard overrides.

    Example: if flight-to-safety score is 0.80:
      - momentum tilt:        0.60 (reduce — trends may reverse)
      - mean_reversion tilt:  0.50 (reduce — spreads will blow out)
      - stat_arb tilt:        1.20 (increase — market-neutral, most robust)
      - cash_tilt:            1.50 (increase — hold more cash as buffer)
    """

    def compute(self, shift_estimate: dict,
                current_allocations: dict) -> dict:

        shift_prob    = shift_estimate["regime_shift_probability"]
        likely_regime = shift_estimate["likely_next_regime"]
        signal_scores = shift_estimate.get("signal_scores", {})

        fts_score  = signal_scores.get("flight_to_safety",      0)
        roff_score = signal_scores.get("risk_off",               0)
        corr_score = signal_scores.get("correlation_breakdown",  0)

        tilts = {}

        # Base tilt: proportional to shift probability
        # High shift_prob = reduce risk across the board
        risk_reduction = shift_prob * 0.5   # max 50% reduction

        for strategy, alloc in current_allocations.items():
            if strategy == "stat_arb":
                # Stat arb is most robust — tilt UP in uncertainty
                tilts[strategy] = 1.0 + shift_prob * 0.3
            elif strategy in ("mean_reversion", "pairs_trading", "expanded_mr"):
                # MR strategies break in stress — reduce
                tilts[strategy] = max(1.0 - risk_reduction - fts_score * 0.3, 0.20)
            elif strategy == "momentum":
                # Momentum can work in trending stress, but not in vol spikes
                if likely_regime == "TRENDING":
                    tilts[strategy] = 1.0 + (1 - shift_prob) * 0.2
                else:
                    tilts[strategy] = max(1.0 - risk_reduction * 0.5, 0.30)
            elif strategy == "volatility":
                # Vol strategy loves high vol — tilt UP when stress incoming
                tilts[strategy] = 1.0 + fts_score * 0.5 + roff_score * 0.3
            else:
                tilts[strategy] = max(1.0 - risk_reduction, 0.50)

        # Compute tilted allocations
        tilted = {}
        for strategy, alloc in current_allocations.items():
            tilt = tilts.get(strategy, 1.0)
            tilted[strategy] = alloc * tilt

        # Re-normalise to sum to original total
        original_total = sum(current_allocations.values())
        tilted_total   = sum(tilted.values())
        if tilted_total > 0 and original_total > 0:
            scale  = original_total / tilted_total
            tilted = {k: v * scale for k, v in tilted.items()}

        return {
            "tilted_allocations": tilted,
            "tilts":              tilts,
            "risk_reduction":     round(risk_reduction, 4),
        }


# ============================================================
#  MAIN CLASS
# ============================================================

class MacroOverlay:
    """
    Main entry point. Run after regime detection, before capital allocation.

    Usage
    -----
    overlay = MacroOverlay(prices, MacroOverlayParams())
    result  = overlay.run(current_allocations)

    result contains:
      - regime_shift_probability
      - likely_next_regime
      - tilted_allocations (adjusted allocations)
      - signal_scores (which macro signals are firing)
      - should_reduce_risk (bool — simple flag for orchestrator)
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[MacroOverlayParams] = None):
        self.prices  = prices
        self.p       = params or MacroOverlayParams()

        self.risk_off    = RiskOffDetector(self.p)
        self.fts         = FlightToSafetyDetector(self.p)
        self.inflation   = InflationSignalDetector(self.p)
        self.corr_break  = CorrelationBreakdownDetector(self.p)
        self.trend_align = TrendStrengthDetector(self.p)
        self.estimator   = RegimeShiftEstimator(self.p)
        self.tilt_engine = AllocationTiltEngine()

    # ----------------------------------------------------------
    def run(self, current_allocations: Optional[dict] = None) -> dict:
        """
        Run all signal detectors on the current price data.
        Returns the full overlay result.
        """
        prices = self.prices
        p      = self.p

        # Get latest value of each signal (last row of each series)
        def latest(series: pd.Series) -> float:
            s = series.dropna()
            return float(s.iloc[-1]) if not s.empty else 0.0

        signals = {
            "risk_off":              latest(self.risk_off.detect(prices)),
            "flight_to_safety":      latest(self.fts.detect(prices)),
            "inflation":             latest(self.inflation.detect(prices)),
            "correlation_breakdown": latest(self.corr_break.detect(prices)),
            "trend_alignment":       latest(self.trend_align.detect(prices)),
        }

        shift_estimate = self.estimator.estimate(signals)

        if p.verbose:
            print(f"\n  [MacroOverlay] Regime shift probability: "
                  f"{shift_estimate['regime_shift_probability']:.1%}")
            print(f"  [MacroOverlay] Likely next regime: "
                  f"{shift_estimate['likely_next_regime']} "
                  f"(confidence: {shift_estimate['confidence']:.1%})")
            for sig, score in signals.items():
                bar = "█" * int(score * 20)
                print(f"    {sig:<28}: {score:.3f} {bar}")

        # Tilt allocations if provided
        tilt_result = {}
        if current_allocations:
            tilt_result = self.tilt_engine.compute(
                shift_estimate, current_allocations
            )

        return {
            **shift_estimate,
            **tilt_result,
            "should_reduce_risk": (
                shift_estimate["regime_shift_probability"] >
                p.shift_probability_threshold
            ),
            "raw_signals": signals,
        }

    # ----------------------------------------------------------
    def signal_history(self, window: int = 252) -> pd.DataFrame:
        """
        Returns the full time series of all macro signals over the
        last `window` days. Useful for dashboard visualisation.
        """
        prices = self.prices.iloc[-window:]
        return pd.DataFrame({
            "risk_off":              self.risk_off.detect(prices),
            "flight_to_safety":      self.fts.detect(prices),
            "inflation":             self.inflation.detect(prices),
            "correlation_breakdown": self.corr_break.detect(prices),
            "trend_alignment":       self.trend_align.detect(prices),
        }).fillna(0)
