import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class CorrelationMonitorParams:

    # --- Correlation calculation ---
    lookback_window:       int   = 60      # Rolling window for return correlation (days)
    min_history:           int   = 20      # Minimum days of history needed to compute

    # --- Concentration thresholds ---
    high_corr_threshold:   float = 0.70    # Cross-strategy correlation above this = warning
    critical_corr_threshold: float = 0.85  # Above this = reduce allocation
    max_portfolio_corr:    float = 0.60    # Max average correlation across all active strategies

    # --- Asset concentration ---
    max_single_asset_exposure: float = 0.40  # Max total $ exposure to any single asset
                                              # across all strategies combined

    # --- Allocation penalty ---
    corr_penalty_factor:   float = 0.50    # Reduce allocation by this fraction when
                                            # critical correlation is detected
                                            # e.g. 0.50 = cut allocation in half

    # --- Reporting ---
    verbose:               bool  = True    # Print warnings to console


# ============================================================
#  POSITION TRACKER
# ============================================================

class PositionTracker:
    """
    Tracks the current signed positions of each strategy across all assets.

    Each strategy reports its positions as a dict:
        { ticker: signed_weight }   e.g. { "AAPL": 0.10, "QQQ": -0.05 }

    Signed weight convention
    ------------------------
    Positive = long exposure
    Negative = short exposure
    Magnitude = fraction of total capital allocated to that strategy
    """

    def __init__(self):
        self.positions: dict[str, dict[str, float]] = {}
        # { strategy_name: { ticker: signed_weight } }

    def update(self, strategy_name: str, positions: dict[str, float]):
        """
        Register or update a strategy's current positions.

        Parameters
        ----------
        strategy_name : name matching orchestrator registry
        positions     : { ticker: signed_weight }
        """
        self.positions[strategy_name] = positions

    def get_all(self) -> dict[str, dict[str, float]]:
        return self.positions

    def get_strategy(self, strategy_name: str) -> dict[str, float]:
        return self.positions.get(strategy_name, {})

    def get_asset_exposure(self) -> pd.DataFrame:
        """
        Returns a DataFrame of signed exposures:
        rows = assets, columns = strategies
        """
        all_tickers = set()
        for pos in self.positions.values():
            all_tickers.update(pos.keys())

        rows = {}
        for ticker in sorted(all_tickers):
            rows[ticker] = {
                strat: pos.get(ticker, 0.0)
                for strat, pos in self.positions.items()
            }

        return pd.DataFrame(rows).T   # assets × strategies

    def get_net_asset_exposure(self) -> pd.Series:
        """
        Returns net signed exposure per asset summed across all strategies.
        This reveals hidden concentration.
        """
        df = self.get_asset_exposure()
        if df.empty:
            return pd.Series(dtype=float)
        return df.sum(axis=1)

    def get_gross_asset_exposure(self) -> pd.Series:
        """
        Returns gross (absolute) exposure per asset summed across all strategies.
        """
        df = self.get_asset_exposure()
        if df.empty:
            return pd.Series(dtype=float)
        return df.abs().sum(axis=1)

    def clear(self):
        self.positions = {}


# ============================================================
#  RETURN CORRELATION ANALYSER
# ============================================================

class ReturnCorrelationAnalyser:
    """
    Computes correlation between strategy equity curves (returns).

    This is the most meaningful correlation measure — it shows whether
    two strategies actually make and lose money at the same time,
    regardless of whether they hold the same assets.

    Two strategies can hold different assets but still be highly correlated
    if they both go long in trending markets and both lose in crashes.
    """

    def __init__(self, params: CorrelationMonitorParams):
        self.p = params

    def compute(self, equity_curves: dict[str, pd.Series]) -> pd.DataFrame:
        """
        Parameters
        ----------
        equity_curves : { strategy_name: equity_series }
                        Equity series from BacktestEngine output

        Returns
        -------
        Correlation matrix DataFrame (strategies × strategies)
        """
        if len(equity_curves) < 2:
            return pd.DataFrame()

        returns = {}
        for name, equity in equity_curves.items():
            if equity is not None and len(equity) >= self.p.min_history:
                ret = equity.pct_change().dropna()
                returns[name] = ret

        if len(returns) < 2:
            return pd.DataFrame()

        returns_df = pd.DataFrame(returns).dropna()

        if len(returns_df) < self.p.min_history:
            return pd.DataFrame()

        return returns_df.tail(self.p.lookback_window).corr()

    def get_high_corr_pairs(
        self,
        corr_matrix: pd.DataFrame,
        threshold: float,
    ) -> list[tuple]:
        """
        Returns list of (strategy_a, strategy_b, correlation) tuples
        where correlation exceeds the threshold.
        """
        if corr_matrix.empty:
            return []

        pairs = []
        strategies = corr_matrix.columns.tolist()

        for i in range(len(strategies)):
            for j in range(i + 1, len(strategies)):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) >= threshold:
                    pairs.append((strategies[i], strategies[j], round(corr, 4)))

        return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)


# ============================================================
#  CONCENTRATION ANALYSER
# ============================================================

class ConcentrationAnalyser:
    """
    Analyses asset-level concentration across all strategies.

    Detects situations where the orchestrator thinks it has
    diversified capital across strategies when in reality
    multiple strategies are all long or short the same assets.
    """

    def __init__(self, params: CorrelationMonitorParams):
        self.p = params

    def analyse(
        self,
        position_tracker: PositionTracker,
        strategy_allocations: dict[str, float],
        total_capital: float,
    ) -> dict:
        """
        Parameters
        ----------
        position_tracker     : PositionTracker with current positions
        strategy_allocations : { strategy_name: allocation_fraction }
        total_capital        : total portfolio capital

        Returns
        -------
        dict with concentration metrics and warnings
        """
        exposure_df   = position_tracker.get_asset_exposure()
        warnings      = []
        concentrations = {}

        if exposure_df.empty:
            return {"concentrations": {}, "warnings": [], "breach": False}

        # Scale positions by strategy allocation
        for strat in exposure_df.columns:
            alloc = strategy_allocations.get(strat, 0.0)
            exposure_df[strat] = exposure_df[strat] * alloc

        # Net and gross per asset across all strategies
        net_exposure   = exposure_df.sum(axis=1)
        gross_exposure = exposure_df.abs().sum(axis=1)

        breach = False
        for asset in gross_exposure.index:
            gross = gross_exposure[asset]
            net   = net_exposure[asset]
            concentrations[asset] = {
                "gross_exposure_pct": round(gross * 100, 2),
                "net_exposure_pct":   round(net  * 100, 2),
                "dollar_exposure":    round(gross * total_capital, 2),
                "strategies_long":    [
                    s for s in exposure_df.columns
                    if exposure_df.loc[asset, s] > 0
                ],
                "strategies_short":   [
                    s for s in exposure_df.columns
                    if exposure_df.loc[asset, s] < 0
                ],
            }

            if gross > self.p.max_single_asset_exposure:
                breach = True
                warnings.append(
                    f"CONCENTRATION WARNING: {asset} has {gross*100:.1f}% gross exposure "
                    f"across strategies (limit: {self.p.max_single_asset_exposure*100:.0f}%)"
                )

            # Hidden same-direction exposure
            long_count  = len(concentrations[asset]["strategies_long"])
            short_count = len(concentrations[asset]["strategies_short"])
            if long_count >= 2:
                strats = concentrations[asset]["strategies_long"]
                warnings.append(
                    f"OVERLAP WARNING: {asset} is LONG in {long_count} strategies "
                    f"simultaneously: {strats}"
                )
            if short_count >= 2:
                strats = concentrations[asset]["strategies_short"]
                warnings.append(
                    f"OVERLAP WARNING: {asset} is SHORT in {short_count} strategies "
                    f"simultaneously: {strats}"
                )

        return {
            "concentrations": concentrations,
            "net_exposure":   net_exposure.round(4).to_dict(),
            "gross_exposure": gross_exposure.round(4).to_dict(),
            "warnings":       warnings,
            "breach":         breach,
        }


# ============================================================
#  ALLOCATION ADJUSTER
# ============================================================

class AllocationAdjuster:
    """
    Adjusts strategy allocations downward when correlation or
    concentration breaches are detected.

    Logic
    -----
    For each pair of strategies above critical_corr_threshold:
        - The lower-Sharpe strategy gets its allocation reduced
          by corr_penalty_factor
        - Freed capital is redistributed to uncorrelated strategies

    For concentration breaches:
        - All strategies contributing to the breach are penalised equally
    """

    def __init__(self, params: CorrelationMonitorParams):
        self.p = params

    def adjust(
        self,
        allocations:      dict[str, float],
        corr_matrix:      pd.DataFrame,
        corr_analyser:    ReturnCorrelationAnalyser,
        concentration:    dict,
        sharpes:          dict[str, float],
    ) -> tuple[dict[str, float], list[str]]:
        """
        Returns adjusted allocations and list of adjustment reasons.
        """
        if allocations is None:
            return allocations, []

        adjusted  = dict(allocations)
        reasons   = []
        p         = self.p

        # ── Correlation penalties ────────────────────────────
        if not corr_matrix.empty:
            critical_pairs = corr_analyser.get_high_corr_pairs(
                corr_matrix, p.critical_corr_threshold
            )

            for strat_a, strat_b, corr in critical_pairs:
                # Penalise the lower-Sharpe strategy
                sharpe_a = sharpes.get(strat_a, 0.0)
                sharpe_b = sharpes.get(strat_b, 0.0)
                penalise = strat_a if sharpe_a <= sharpe_b else strat_b
                keep     = strat_b if penalise == strat_a else strat_a

                if adjusted.get(penalise, 0) > 0:
                    old_alloc = adjusted[penalise]
                    new_alloc = old_alloc * (1 - p.corr_penalty_factor)
                    freed     = old_alloc - new_alloc
                    adjusted[penalise] = new_alloc

                    # Redistribute freed capital to the better strategy
                    adjusted[keep] = adjusted.get(keep, 0.0) + freed

                    reasons.append(
                        f"Corr penalty: {penalise} reduced {old_alloc*100:.1f}% → "
                        f"{new_alloc*100:.1f}% (corr={corr} with {keep})"
                    )

        # ── Concentration penalties ───────────────────────────
        if concentration.get("breach", False):
            for warning in concentration.get("warnings", []):
                if "CONCENTRATION" in warning:
                    # Find which strategies contribute — penalise all equally
                    asset = warning.split(":")[1].strip().split(" ")[0]
                    conc  = concentration["concentrations"].get(asset, {})
                    contributing = (
                        conc.get("strategies_long", []) +
                        conc.get("strategies_short", [])
                    )
                    for strat in contributing:
                        if adjusted.get(strat, 0) > 0:
                            old = adjusted[strat]
                            adjusted[strat] = old * (1 - p.corr_penalty_factor * 0.5)
                            reasons.append(
                                f"Concentration penalty: {strat} reduced "
                                f"{old*100:.1f}% → {adjusted[strat]*100:.1f}% "
                                f"(asset: {asset})"
                            )

        # 2026-07-19 fix: re-normalise ONLY downward (total > 1). The monitor
        # exists to PENALISE risk — blanket renormalisation scaled allocations
        # back UP, re-inflating a capped sole-active strategy 0.55 → 1.00
        # straight through the per-strategy cap the allocator had just
        # enforced. Capital freed by penalties (or held back by caps) stays
        # in cash.
        total = sum(v for v in adjusted.values() if v > 0)
        if total > 1.0 + 1e-9:
            adjusted = {k: (v / total if v > 0 else 0.0) for k, v in adjusted.items()}

        return adjusted, reasons


# ============================================================
#  PORTFOLIO CORRELATION MONITOR — MAIN CLASS
# ============================================================

class PortfolioCorrelationMonitor:
    """
    Monitors and corrects for hidden correlation and concentration risk
    across all active strategies in the portfolio.

    Integration point
    -----------------
    Called from PortfolioOrchestrator.run() after initial allocations
    are computed. Returns adjusted allocations + full risk report.

    Usage
    -----
    monitor = PortfolioCorrelationMonitor(params)

    # After each strategy runs its backtest:
    monitor.update_positions("mean_reversion", {"AAPL": 0.10, "QQQ": -0.05})
    monitor.update_equity("mean_reversion", equity_curve_series)

    # After orchestrator computes allocations:
    result = monitor.run(
        allocations          = orch_allocations,
        strategy_allocations = orch_allocations,
        sharpes              = { "mean_reversion": 1.2, ... },
        total_capital        = 100_000,
    )
    adjusted_allocs = result["adjusted_allocations"]
    """

    def __init__(self, params: Optional[CorrelationMonitorParams] = None):
        self.params       = params or CorrelationMonitorParams()
        self.tracker      = PositionTracker()
        self.equity_curves: dict[str, pd.Series] = {}

        self.corr_analyser    = ReturnCorrelationAnalyser(self.params)
        self.conc_analyser    = ConcentrationAnalyser(self.params)
        self.adjuster         = AllocationAdjuster(self.params)

    # ----------------------------------------------------------
    def update_positions(self, strategy_name: str, positions: dict[str, float]):
        """
        Register current positions for a strategy.
        Call this after each strategy generates signals.

        Parameters
        ----------
        positions : { ticker: signed_weight }
                    weight = fraction of strategy's own allocated capital
                    e.g. {"AAPL": 0.10, "QQQ": -0.10} = 10% long AAPL, 10% short QQQ
        """
        self.tracker.update(strategy_name, positions)

    # ----------------------------------------------------------
    def update_equity(self, strategy_name: str, equity_curve: pd.Series):
        """Register equity curve from BacktestEngine for correlation analysis."""
        if equity_curve is not None and not equity_curve.empty:
            self.equity_curves[strategy_name] = equity_curve

    # ----------------------------------------------------------
    def run(
        self,
        allocations:     dict[str, float],
        sharpes:         dict[str, float],
        total_capital:   float,
    ) -> dict:
        """
        Full monitor pipeline.

        Returns
        -------
        dict with:
          adjusted_allocations : allocations after correlation/concentration penalties
          corr_matrix          : strategy return correlation matrix
          high_corr_pairs      : pairs above warning threshold
          critical_corr_pairs  : pairs above critical threshold
          concentration        : per-asset exposure breakdown
          adjustment_reasons   : list of penalty explanations
          risk_score           : 0–100 summary risk score
        """
        p = self.params

        # 1. Return correlation matrix
        corr_matrix = self.corr_analyser.compute(self.equity_curves)

        # 2. High / critical correlation pairs
        high_corr_pairs = []
        critical_pairs  = []
        if not corr_matrix.empty:
            high_corr_pairs = self.corr_analyser.get_high_corr_pairs(
                corr_matrix, p.high_corr_threshold
            )
            critical_pairs = self.corr_analyser.get_high_corr_pairs(
                corr_matrix, p.critical_corr_threshold
            )

        # 3. Concentration analysis
        concentration = self.conc_analyser.analyse(
            self.tracker, allocations, total_capital
        )

        # 4. Print warnings
        if p.verbose:
            if high_corr_pairs:
                print("\n  [Monitor] Correlation warnings:")
                for a, b, c in high_corr_pairs:
                    level = "⚠️  CRITICAL" if abs(c) >= p.critical_corr_threshold else "ℹ️  WARNING"
                    print(f"    {level}: {a} ↔ {b}  corr={c}")
            if concentration["warnings"]:
                print("\n  [Monitor] Concentration warnings:")
                for w in concentration["warnings"]:
                    print(f"    ⚠️  {w}")
            if not high_corr_pairs and not concentration["warnings"]:
                print("\n  [Monitor] No correlation or concentration issues detected.")

        # 5. Adjust allocations
        adjusted, reasons = self.adjuster.adjust(
            allocations   = allocations,
            corr_matrix   = corr_matrix,
            corr_analyser = self.corr_analyser,
            concentration = concentration,
            sharpes       = sharpes,
        )

        # 6. Risk score (0 = clean, 100 = severe overlap)
        risk_score = self._compute_risk_score(
            corr_matrix, high_corr_pairs, concentration
        )

        return {
            "adjusted_allocations": adjusted,
            "corr_matrix":          corr_matrix,
            "high_corr_pairs":      high_corr_pairs,
            "critical_corr_pairs":  critical_pairs,
            "concentration":        concentration,
            "adjustment_reasons":   reasons,
            "risk_score":           risk_score,
        }

    # ----------------------------------------------------------
    def get_exposure_table(self) -> pd.DataFrame:
        """Returns a clean per-asset exposure table for display."""
        df = self.tracker.get_asset_exposure()
        if df.empty:
            return pd.DataFrame()
        df["NET"]   = df.sum(axis=1)
        df["GROSS"] = df.abs().sum(axis=1)
        return df.round(4)

    # ----------------------------------------------------------
    def _compute_risk_score(
        self,
        corr_matrix:     pd.DataFrame,
        high_corr_pairs: list,
        concentration:   dict,
    ) -> int:
        """
        Simple 0–100 risk score.
        0  = fully uncorrelated, no concentration
        100 = severe overlap across strategies
        """
        score = 0

        # Correlation component (max 60 points)
        if not corr_matrix.empty and len(corr_matrix) > 1:
            # Average off-diagonal absolute correlation
            mask     = ~np.eye(len(corr_matrix), dtype=bool)
            vals     = corr_matrix.values[mask]
            avg_corr = float(np.nanmean(np.abs(vals)))
            if not np.isnan(avg_corr):
                score += int(avg_corr * 60)

        # High correlation pairs (max 20 points)
        score += min(len(high_corr_pairs) * 5, 20)

        # Concentration (max 20 points)
        if concentration.get("breach", False):
            score += 20
        elif concentration.get("warnings"):
            score += 10

        return min(score, 100)
