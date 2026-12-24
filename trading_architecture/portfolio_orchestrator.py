import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
from portfolio_correlation_monitor import PortfolioCorrelationMonitor, CorrelationMonitorParams


# ============================================================
#  ENUMS
# ============================================================

class MarketRegime(Enum):
    MEAN_REVERTING = "mean_reverting"
    TRENDING       = "trending"
    HIGH_VOL       = "high_vol"
    LOW_VOL        = "low_vol"
    UNKNOWN        = "unknown"


class AllocationMethod(Enum):
    EQUAL       = "equal"
    SHARPE      = "sharpe"
    RISK_PARITY = "risk_parity"


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class OrchestratorParams:

    # --- Allocation ---
    total_capital:    float = 100_000.0
    allocation_method: str  = "sharpe"     # "equal" | "sharpe" | "risk_parity"

    # --- Regime detection ---
    regime_lookback:      int   = 60
    vol_high_threshold:   float = 0.25
    vol_low_threshold:    float = 0.08
    trend_adx_threshold:  float = 25.0
    hurst_mr_threshold:   float = 0.45

    # --- Strategy regime rules ---
    strategy_regime_rules: dict = field(default_factory=lambda: {
        "mean_reversion": [MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL],
        # Cross-sectional momentum is a relative-strength FACTOR (rank the
        # universe, hold the leaders), not single-asset trend-timing — so it is
        # regime-robust, not confined to trending markets. Validated positive
        # in every 2-year sub-period of 2018–2026, a stretch the detector
        # labels mean-reverting; restricting it to TRENDING/HIGH_VOL would ban
        # it permanently on this universe. Hence all four core regimes, PLUS
        # UNKNOWN (2026-07-19): with the perm-entropy fix the detector says
        # UNKNOWN whenever no base signal fires — an honest "can't tell" must
        # not liquidate the one OOS-validated factor book by accident.
        "momentum":       [MarketRegime.TRENDING,       MarketRegime.HIGH_VOL,
                           MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL,
                           MarketRegime.UNKNOWN],
        "pairs_trading":  [MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL],
        "volatility":     [MarketRegime.HIGH_VOL],
        "stat_arb":       [MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL,
                           MarketRegime.UNKNOWN],
        # 2026-07-19: carry was ABSENT from this dict, so rules.get() defaulted
        # it to ALL regimes — including the HIGH_VOL/TRENDING carry-unwind
        # regimes its own module documents as fatal. Mirrors
        # CarryParams.allowed_regimes (which nothing reads — this dict is the
        # enforcement point).
        "carry":          [MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL],
        # expanded_mr is the only OOS-validated strategy (WFO 2026-07-03);
        # MR-family regimes plus UNKNOWN (same honesty rationale as momentum),
        # excluding HIGH_VOL/TRENDING where mean reversion genuinely dies.
        "expanded_mr":    [MarketRegime.MEAN_REVERTING, MarketRegime.LOW_VOL,
                           MarketRegime.UNKNOWN],
    })

    # --- Permutation entropy ---
    # Permutation entropy detects structural complexity changes that Hurst
    # and ADX can miss — particularly during regime transitions where
    # autocorrelation is near zero but ordering patterns are non-random.
    # Computed on ordinal patterns of length perm_order over the return series.
    use_perm_entropy:     bool  = True  # Add permutation entropy to regime signal
    perm_order:           int   = 3     # Pattern length (3=6 patterns, 4=24 patterns)
    perm_delay:           int   = 1     # Lag between elements in each pattern
    perm_low_threshold:   float = 0.85  # Below this = low complexity = TRENDING signal
    perm_high_threshold:  float = 0.95  # Above this = high complexity = MEAN_REVERTING signal
    # Thresholds are fractions of maximum entropy (log2(order!) normalised to 0-1)
    # 2026-07-19 fix: permutation entropy may only CONFIRM a regime when at
    # least one base signal (vol / trend / Hurst) fired. At order 3 over 60
    # samples, normalised entropy > 0.95 is near-certain for any diversified
    # return series, so as a standalone vote it hardcoded MEAN_REVERTING
    # forever (observed: hurst 0.557 FAILING the MR test, vol and ADX silent,
    # perm 0.966 sole decider). No base signal → honest UNKNOWN.
    perm_confirm_only:    bool  = True

    # --- Risk limits ---
    max_allocation_per_strategy: float = 0.50
    min_allocation_per_strategy: float = 0.05
    min_sharpe_to_allocate:      float = 0.0
    max_drawdown_to_allocate:    float = 0.30

    # --- Benchmark-relative gate (2026-08-21 audit) ---
    # "Sharpe above cash" is a test almost any long-only equity book passes:
    # the T-bill sweep alone clears it, and a 0.9-beta book inherits the
    # market's Sharpe without adding anything. The 2026-08-21 audit measured
    # momentum at Sharpe 0.564 (gate: pass) while it simultaneously LOST to
    # equal-weighting its own universe on return, Sharpe and drawdown, with
    # alpha t = 0.28. So capital is now gated on the question that matters:
    # does the strategy beat holding its own universe, by more than noise?
    #
    # The t-statistic is Newey-West corrected (Bartlett kernel) because daily
    # excess returns from a monthly-rebalanced book are strongly
    # autocorrelated, and an OLS standard error would overstate significance
    # by roughly the square root of the holding period.
    #
    # Fails closed: a strategy that supplies no equity curve cannot be
    # measured, and "not measured" is not "passed" (same principle as the
    # 2026-07-19 Sharpe-exactly-0.0 fix below).
    require_benchmark_edge: bool  = True
    min_excess_tstat:       float = 2.0
    # Names dropped from the benchmark basket. Anything the execution layer
    # would never buy must not drag the bar DOWN — leaving VXX's structural
    # decay in the benchmark would make the gate easier to clear, not harder.
    benchmark_exclude:      tuple = ()

    # --- Execution reality (2026-07-19) ---
    # Strategies named here are never marked active: the execution layer has
    # no path for them (spread/pair books aren't auto-executed; long_only
    # skips pair legs wholesale), so "allocating" to them only parked capital
    # fictitiously — the allocator's 5% floor + water-filling handed four
    # Sharpe-0.000 strategies 45% of the book. Set from config/main so the
    # policy layer that knows EXECUTION.long_only decides the membership.
    unallocatable_strategies: tuple = ()


# ============================================================
#  STRATEGY RECORD
# ============================================================

@dataclass
class StrategyRecord:
    name:              str
    enabled:           bool  = True
    sharpe:            float = 0.0
    annual_return:     float = 0.0
    max_drawdown:      float = 0.0
    win_rate:          float = 0.0
    total_trades:      int   = 0
    allocated_pct:     float = 0.0
    allocated_capital: float = 0.0
    active:            bool  = False
    regime_reason:     str   = ""
    # Benchmark-relative edge (2026-08-21). measured=False means no equity
    # curve was supplied, so the strategy could not be tested at all.
    excess_ann_pct:    float = 0.0
    excess_tstat:      float = 0.0
    measured:          bool  = False


# ============================================================
#  ADAPTIVE PARAMETER ENGINE
# ============================================================

class AdaptiveParamEngine:
    """
    Returns regime-adjusted parameters for every strategy.

    Why this exists
    ---------------
    Static parameters assume market conditions never change.
    In practice:
      - High vol → spreads widen → need wider entry_z to avoid noise
      - High vol → position size should shrink (more $ risk per unit move)
      - Low vol  → spreads are tight → entry_z can be tighter for more signals
      - Trending → momentum threshold needs to rise to filter weak trends

    Design
    ------
    Each regime has a parameter override dict per strategy.
    Only the keys present in the override are changed —
    everything else stays at its default from the strategy's own params.

    How to use in main.py
    ---------------------
    result       = orch.run()
    adaptive     = result["adaptive_params"]
    mr_overrides = adaptive["mean_reversion"]   # dict of param overrides
    # Apply: strat_params.entry_z = mr_overrides.get("entry_z", strat_params.entry_z)
    """

    # ── Regime parameter table ────────────────────────────────
    # Format: { regime: { strategy: { param: value } } }
    REGIME_PARAMS = {

        MarketRegime.HIGH_VOL: {
            "mean_reversion": {
                "entry_z":            2.5,    # wider — avoid noise in volatile spreads
                "stop_z":             4.5,    # wider stop — spreads can overshoot more
                "exit_z":             0.5,    # exit before full reversion (take profits)
                "capital_per_trade":  0.06,   # smaller — more $ risk per unit in high vol
                "lookback_window":    40,     # shorter — regime shifts faster
                "trend_slope_threshold": 0.003,  # less sensitive regime filter
            },
            "pairs_trading": {
                "entry_z":            2.5,
                "stop_z":             4.5,
                "exit_z":             0.5,
                "capital_per_trade":  0.06,
                "min_rolling_corr":   0.50,   # relax corr filter — vol disrupts correlation
            },
            "momentum": {
                "momentum_threshold": 0.03,   # higher bar — filter weak breakouts
                "capital_per_trade":  0.12,   # larger — momentum works well in high vol
                "rsi_upper":          75.0,   # wider RSI bands — allow more extreme readings
                "rsi_lower":          25.0,
            },
            "volatility": {
                "entry_vol_pct":      0.18,   # lower trigger — enter vol trades sooner
                "capital_per_trade":  0.10,
            },
            "stat_arb": {
                "entry_z":            2.5,
                "stop_z":             4.5,
                "capital_per_trade":  0.06,
            },
            # BacktestParams overrides (apply to bt_params)
            "_backtest": {
                "capital_per_trade":  0.06,
                "vol_target_pct":     0.008,  # tighter vol target in high vol
            },
        },

        MarketRegime.TRENDING: {
            "mean_reversion": {
                "entry_z":            2.5,    # wider — don't fight the trend
                "stop_z":             3.5,
                "capital_per_trade":  0.05,   # smaller — MR underperforms in trends
                "use_regime_filter":  True,   # ensure regime filter is active
            },
            "pairs_trading": {
                "entry_z":            2.5,
                "capital_per_trade":  0.05,
            },
            "momentum": {
                "momentum_threshold": 0.015,  # lower bar — catch trend early
                "capital_per_trade":  0.15,   # larger — momentum is primary strategy
                "fast_ma":            15,     # faster MA — more responsive to trend
                "slow_ma":            40,
            },
            "volatility": {
                "entry_vol_pct":      0.22,
                "capital_per_trade":  0.08,
            },
            "stat_arb": {
                "entry_z":            2.5,
                "capital_per_trade":  0.05,
            },
            "_backtest": {
                "capital_per_trade":  0.10,
                "vol_target_pct":     0.010,
            },
        },

        MarketRegime.MEAN_REVERTING: {
            "mean_reversion": {
                "entry_z":            2.0,    # standard — ideal regime for this strategy
                "stop_z":             3.5,
                "exit_z":             0.0,    # ride full reversion to mean
                "capital_per_trade":  0.10,
                "lookback_window":    60,
            },
            "pairs_trading": {
                "entry_z":            2.0,
                "stop_z":             3.5,
                "exit_z":             0.5,
                "capital_per_trade":  0.10,
                "min_rolling_corr":   0.60,
            },
            "momentum": {
                "momentum_threshold": 0.025,  # higher — avoid false breakouts in MR regime
                "capital_per_trade":  0.06,
            },
            "volatility": {
                "entry_vol_pct":      0.20,
                "capital_per_trade":  0.08,
            },
            "stat_arb": {
                "entry_z":            2.0,
                "stop_z":             3.5,
                "exit_z":             0.5,
                "capital_per_trade":  0.10,
            },
            "_backtest": {
                "capital_per_trade":  0.10,
                "vol_target_pct":     0.010,
            },
        },

        MarketRegime.LOW_VOL: {
            "mean_reversion": {
                "entry_z":            1.8,    # tighter — spreads are calmer, more signals
                "stop_z":             3.0,
                "exit_z":             0.0,
                "capital_per_trade":  0.12,   # larger — lower risk per trade in low vol
                "lookback_window":    80,     # longer — slower regime, more stable stats
            },
            "pairs_trading": {
                "entry_z":            1.8,
                "stop_z":             3.0,
                "capital_per_trade":  0.12,
                "min_rolling_corr":   0.65,   # tighter correlation requirement
            },
            "momentum": {
                "momentum_threshold": 0.030,  # higher bar — trends are weak in low vol
                "capital_per_trade":  0.05,
            },
            "volatility": {
                "entry_vol_pct":      0.10,   # lower threshold — low vol is the signal
                "capital_per_trade":  0.10,
                "mode":               "long_vol",  # expect vol to expand from suppressed state
            },
            "stat_arb": {
                "entry_z":            1.8,
                "stop_z":             3.0,
                "capital_per_trade":  0.12,
                "residual_zscore_window": 40,  # longer window in stable regime
            },
            "_backtest": {
                "capital_per_trade":  0.12,
                "vol_target_pct":     0.012,  # slightly larger vol target in calm conditions
            },
        },

        MarketRegime.UNKNOWN: {
            "mean_reversion": {
                "entry_z":            2.2,    # slightly conservative
                "stop_z":             3.5,
                "capital_per_trade":  0.08,
            },
            "pairs_trading": {
                "entry_z":            2.2,
                "capital_per_trade":  0.08,
            },
            "momentum": {
                "momentum_threshold": 0.025,
                "capital_per_trade":  0.08,
            },
            "volatility": {
                "capital_per_trade":  0.08,
            },
            "stat_arb": {
                "entry_z":            2.2,
                "capital_per_trade":  0.08,
            },
            "_backtest": {
                "capital_per_trade":  0.08,
                "vol_target_pct":     0.010,
            },
        },
    }

    def get(self, regime: MarketRegime) -> dict:
        """
        Returns the full adaptive parameter dict for the given regime.

        Returns
        -------
        dict of { strategy_name: { param: value } }
        Includes "_backtest" key for BacktestParams overrides.
        """
        return self.REGIME_PARAMS.get(regime, self.REGIME_PARAMS[MarketRegime.UNKNOWN])

    def apply_to_params(self, params_obj, overrides: dict) -> object:
        """
        Applies override dict to any params dataclass in-place.

        Usage
        -----
        adaptive = AdaptiveParamEngine()
        overrides = adaptive.get(regime)["mean_reversion"]
        adaptive.apply_to_params(strat_params, overrides)
        """
        for key, value in overrides.items():
            if hasattr(params_obj, key):
                setattr(params_obj, key, value)
        return params_obj


# ============================================================
#  REGIME DETECTOR
# ============================================================

class RegimeDetector:

    def __init__(self, params: OrchestratorParams):
        self.params = params

    def detect(self, prices: pd.DataFrame) -> dict:
        p            = self.params
        port_returns = prices.pct_change().dropna().mean(axis=1)
        recent       = port_returns.tail(p.regime_lookback)

        ann_vol = recent.std() * np.sqrt(252)
        if ann_vol > p.vol_high_threshold:
            vol_regime = MarketRegime.HIGH_VOL
        elif ann_vol < p.vol_low_threshold:
            vol_regime = MarketRegime.LOW_VOL
        else:
            vol_regime = None

        adx_proxy = self._adx_proxy(recent)
        trend_regime = MarketRegime.TRENDING if adx_proxy > p.trend_adx_threshold else None

        hurst = self._hurst(prices.mean(axis=1).tail(p.regime_lookback * 2))
        mr_regime = MarketRegime.MEAN_REVERTING if hurst < p.hurst_mr_threshold else None

        # ── Permutation entropy ───────────────────────────────────────────
        # Fourth signal: structural complexity of the return sequence.
        # Detects regime transitions that Hurst and ADX can miss —
        # particularly when autocorrelation is near zero but the ordering
        # of up/down patterns has non-random structure.
        base_regimes   = [r for r in [vol_regime, trend_regime, mr_regime]
                          if r is not None]
        perm_ent       = None
        perm_regime    = None
        if p.use_perm_entropy:
            perm_ent = self._permutation_entropy(
                recent,
                order = p.perm_order,
                delay = p.perm_delay,
            )
            # Confirmation-only (default): perm entropy may add its tag only
            # when a base signal fired — it must never be the sole decider
            # (see perm_confirm_only note in OrchestratorParams).
            if not p.perm_confirm_only or base_regimes:
                # Low complexity (structured patterns) → TRENDING confirmation
                if perm_ent < p.perm_low_threshold and trend_regime is None:
                    perm_regime = MarketRegime.TRENDING
                # High complexity (random patterns) → MEAN_REVERTING confirmation
                elif perm_ent > p.perm_high_threshold and mr_regime is None:
                    perm_regime = MarketRegime.MEAN_REVERTING

        all_regimes = [r for r in [vol_regime, trend_regime, mr_regime, perm_regime]
                       if r is not None]

        if   MarketRegime.HIGH_VOL       in all_regimes: primary = MarketRegime.HIGH_VOL
        elif MarketRegime.TRENDING       in all_regimes: primary = MarketRegime.TRENDING
        elif MarketRegime.MEAN_REVERTING in all_regimes: primary = MarketRegime.MEAN_REVERTING
        elif MarketRegime.LOW_VOL        in all_regimes: primary = MarketRegime.LOW_VOL
        else:
            primary     = MarketRegime.UNKNOWN
            all_regimes = [MarketRegime.UNKNOWN]

        return {
            "primary_regime": primary,
            "all_regimes":    all_regimes,
            "metrics": {
                "ann_vol":    round(ann_vol,   4),
                "adx_proxy":  round(adx_proxy, 4),
                "hurst":      round(hurst,     4),
                "perm_entropy": round(perm_ent, 4) if perm_ent is not None else None,
            }
        }

    @staticmethod
    def _adx_proxy(returns: pd.Series, window: int = 14) -> float:
        if len(returns) < window:
            return 0.0
        rolling_mean = returns.rolling(window).mean().dropna()
        rolling_std  = returns.rolling(window).std().dropna()
        if rolling_std.mean() == 0:
            return 0.0
        return float(abs(rolling_mean.mean()) / rolling_std.mean() * 100)

    @staticmethod
    def _hurst(series: pd.Series, max_lag: int = 20) -> float:
        series = series.dropna().values
        if len(series) < max_lag * 2:
            return 0.5
        lags = range(2, max_lag)
        tau  = [np.std(np.subtract(series[lag:], series[:-lag])) for lag in lags]
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return float(poly[0])

    @staticmethod
    def _permutation_entropy(series: pd.Series,
                              order: int = 3,
                              delay: int = 1) -> float:
        """
        Permutation entropy on ordinal patterns of the return series.

        Unlike Shannon entropy on return magnitudes (which overlaps with
        volatility), permutation entropy operates on the ORDERING of values
        rather than their sizes. This captures structural complexity that
        Hurst and ADX can miss during regime transitions.

        How it works
        ------------
        1. For each position i, extract a pattern of length `order`:
               pattern = [r[i], r[i+delay], r[i+2*delay], ..., r[i+(order-1)*delay]]
        2. Convert to an ordinal pattern (the argsort of the values).
               e.g. [0.3, -0.1, 0.5] → argsort → (1, 0, 2) → rank pattern
        3. Count the frequency of each of the order! possible patterns.
        4. Compute Shannon entropy on those frequencies, normalised to [0, 1].

        Interpretation (normalised, 0 to 1)
        ------------------------------------
        Near 0 = one or few patterns dominate = highly structured, predictable.
                 Typically indicates a strong trend (same ordinal pattern repeats).
        Near 1 = all patterns equally likely = maximum randomness / complexity.
                 Typical in efficient mean-reverting regimes.
        Mid (~0.85-0.95) = transition or mixed regime.

        This differs from Hurst: Hurst measures autocorrelation in magnitudes.
        Permutation entropy measures regularity in the sequence of up/down patterns.
        A series can have near-zero autocorrelation (Hurst ≈ 0.5) but still
        have non-random pattern structure that permutation entropy detects.

        Parameters
        ----------
        series : return series (not price levels)
        order  : pattern length. 3 = 6 possible patterns. 4 = 24. 5 = 120.
        delay  : lag between elements in each pattern (1 = consecutive days)

        Returns
        -------
        float in [0, 1] — normalised permutation entropy
        """
        arr = series.dropna().values
        n   = len(arr)
        min_len = order * delay + order
        if n < min_len:
            return 0.5   # insufficient data — neutral value

        # Generate all ordinal patterns
        from math import factorial
        max_patterns = factorial(order)
        pattern_counts = {}

        for i in range(n - (order - 1) * delay):
            # Extract pattern elements with delay
            pattern = tuple(arr[i + j * delay] for j in range(order))
            # Convert to ordinal rank pattern (argsort of the values)
            rank = tuple(sorted(range(order), key=lambda k: pattern[k]))
            pattern_counts[rank] = pattern_counts.get(rank, 0) + 1

        total = sum(pattern_counts.values())
        if total == 0:
            return 0.5

        # Normalised Shannon entropy on pattern frequencies
        probs = [c / total for c in pattern_counts.values()]
        # Add small epsilon to avoid log(0)
        raw_entropy = -sum(p * np.log2(p + 1e-12) for p in probs if p > 0)
        max_entropy = np.log2(max_patterns)  # log2(order!)

        return float(raw_entropy / max_entropy) if max_entropy > 0 else 0.5


# ============================================================
#  CAPITAL ALLOCATOR
# ============================================================

class CapitalAllocator:

    def __init__(self, params: OrchestratorParams):
        self.params = params

    def allocate(self, strategies: dict[str, StrategyRecord]) -> dict[str, float]:
        p      = self.params
        active = {k: v for k, v in strategies.items() if v.active}

        if not active:
            return {k: 0.0 for k in strategies}

        method = AllocationMethod(p.allocation_method)

        if method == AllocationMethod.EQUAL:
            raw = {k: 1.0 for k in active}

        elif method == AllocationMethod.SHARPE:
            sharpes = {k: max(v.sharpe, 0.0) for k, v in active.items()}
            total   = sum(sharpes.values())
            raw     = {k: (s / total if total > 0 else 1.0 / len(active))
                       for k, s in sharpes.items()}

        elif method == AllocationMethod.RISK_PARITY:
            inv_dd = {k: 1.0 / max(v.max_drawdown, 0.01) for k, v in active.items()}
            total  = sum(inv_dd.values())
            raw    = {k: v / total for k, v in inv_dd.items()}

        else:
            raw = {k: 1.0 / len(active) for k in active}

        # ── Capped normalisation (water-filling) ─────────────────────────
        # Normalise the active weights to sum 1, then enforce the per-strategy
        # ceiling AFTER normalising — redistributing any excess to the
        # uncapped strategies until none exceeds the cap.
        #
        # The previous approach (clip each raw weight to [min,max], then
        # divide by the total) silently VIOLATED the cap: a strategy holding
        # nearly all the Sharpe was clipped to `max`, but renormalising then
        # divided by a sub-1 total and pushed it straight back above the cap
        # (carry reached 77% under a documented 50% cap this way). Water-
        # filling keeps the ceiling binding.
        cap   = p.max_allocation_per_strategy
        floor = p.min_allocation_per_strategy
        names = [k for k in strategies if k in active]
        rawp  = {k: max(raw[k], 0.0) for k in names}

        # Floors that can't fit under 100% are a misconfiguration — fall back
        # to equal weights. Caps that can't REACH 100% are NOT: the cap is a
        # risk limit, so every strategy saturates at the cap and the
        # remainder stays in cash (allocations legitimately sum < 1).
        # 2026-07-19: the old guard also fell back to equal weights when
        # cap × n_active < 1, which UNCAPPED the book exactly when honest
        # gating leaves few strategies active — a sole active strategy took
        # 100% straight through a documented 55% cap. The water-filling loop
        # below already terminates correctly in that state (all at cap).
        if floor * len(names) > 1 + 1e-9:
            w = {k: 1.0 / len(names) for k in names}
        else:
            s = sum(rawp.values())
            w = {k: (rawp[k] / s if s > 0 else 1.0 / len(names)) for k in names}
            # Clamp to [floor, cap], then redistribute the shortfall/excess
            # among the strategies that can still move — proportional to their
            # raw weight (equal split when the raw weights are all zero). This
            # keeps the per-strategy ceiling binding, unlike clip-then-
            # renormalise which pushed a dominant strategy back over the cap.
            for _ in range(4 * len(names) + 4):
                w = {k: min(max(v, floor), cap) for k, v in w.items()}
                diff = 1.0 - sum(w.values())
                if abs(diff) < 1e-12:
                    break
                if diff > 0:
                    movable = [k for k in names if w[k] < cap - 1e-12]
                else:
                    movable = [k for k in names if w[k] > floor + 1e-12]
                if not movable:
                    break
                base = sum(rawp[k] for k in movable)
                for k in movable:
                    share = (rawp[k] / base) if base > 1e-12 else (1.0 / len(movable))
                    w[k] += diff * share

        return {k: (w[k] if k in w else 0.0) for k in strategies}


# ============================================================
#  PORTFOLIO ORCHESTRATOR
# ============================================================

class PortfolioOrchestrator:
    """
    Central brain of the trading system.

    Now includes AdaptiveParamEngine — run() returns adaptive_params
    so every strategy can adjust its own parameters to the current regime.
    """

    def __init__(self, prices: pd.DataFrame, params: Optional[OrchestratorParams] = None):
        self.prices      = prices
        self.params      = params or OrchestratorParams()
        self.strategies: dict[str, StrategyRecord] = {}
        self._bench_cache: Optional[pd.Series] = None

        self.regime_detector  = RegimeDetector(self.params)
        self.allocator        = CapitalAllocator(self.params)
        self.adaptive_engine  = AdaptiveParamEngine()
        self.monitor          = PortfolioCorrelationMonitor(CorrelationMonitorParams())

    # ----------------------------------------------------------
    def register_strategy(
        self,
        name:            str,
        backtest_report: dict,
        enabled:         bool = True,
        equity_curve:    object = None,
    ):
        """
        equity_curve : the strategy's backtest equity curve (Series, or the
            DataFrame BacktestEngine returns — indexed by date or carrying a
            "date" column). Required to clear the benchmark gate; omitting it
            leaves the record unmeasured, which fails closed.
        """
        rec = StrategyRecord(
            name          = name,
            enabled       = enabled,
            sharpe        = backtest_report.get("sharpe_ratio",      0.0),
            annual_return = backtest_report.get("annual_return_pct", 0.0),
            max_drawdown  = backtest_report.get("max_drawdown_pct",  0.0) / 100,
            win_rate      = backtest_report.get("win_rate_pct",      0.0),
            total_trades  = backtest_report.get("total_trades",      0),
        )
        excess = self._excess_stats(equity_curve)
        if excess is not None:
            rec.excess_ann_pct, rec.excess_tstat = excess
            rec.measured = True
        self.strategies[name] = rec

    # ----------------------------------------------------------
    #  Benchmark-relative edge (2026-08-21 audit)
    # ----------------------------------------------------------
    def _benchmark_returns(self) -> pd.Series:
        """
        Daily return of equal-weighting the tradable universe — the honest
        do-nothing alternative for the same capital. Memoised per orchestrator
        because every registered strategy asks for it.
        """
        if getattr(self, "_bench_cache", None) is None:
            cols = [c for c in self.prices.columns
                    if c not in (self.params.benchmark_exclude or ())]
            basket = self.prices[cols] if cols else self.prices
            self._bench_cache = (basket.pct_change(fill_method=None)
                                 .mean(axis=1).fillna(0.0))
        return self._bench_cache

    @staticmethod
    def _curve_to_series(equity_curve) -> Optional[pd.Series]:
        """Normalise the two equity-curve shapes the engines emit."""
        if equity_curve is None:
            return None
        try:
            if isinstance(equity_curve, pd.DataFrame):
                if equity_curve.empty:
                    return None
                eq = (equity_curve.set_index("date")["equity"]
                      if "date" in equity_curve.columns else equity_curve["equity"])
            else:
                eq = equity_curve
            eq = pd.Series(eq).dropna()
            return eq if len(eq) > 1 else None
        except Exception:
            return None

    @staticmethod
    def _newey_west_tstat(x: np.ndarray) -> float:
        """
        t-statistic for mean(x) != 0 with a Bartlett-kernel HAC variance.
        Lag truncation follows the standard 4*(n/100)^(2/9) rule. Returns 0.0
        (i.e. "no evidence") on any degenerate input rather than raising —
        this sits on the path of a trading run.
        """
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n < 60:
            return 0.0
        mu = float(x.mean())
        e  = x - mu
        max_lag = min(int(4 * (n / 100) ** (2 / 9)), n - 1)
        var = float(e @ e) / n
        for lag in range(1, max_lag + 1):
            cov = float(e[lag:] @ e[:-lag]) / n
            var += 2.0 * (1.0 - lag / (max_lag + 1)) * cov
        if var <= 0:
            return 0.0
        se = np.sqrt(var / n)
        return float(mu / se) if se > 0 else 0.0

    def _excess_stats(self, equity_curve) -> Optional[tuple]:
        """(annualised excess return %, Newey-West t) vs the equal-weight
        universe, or None when the curve cannot be measured."""
        eq = self._curve_to_series(equity_curve)
        if eq is None:
            return None
        try:
            strat = eq.pct_change(fill_method=None).dropna()
            bench = self._benchmark_returns().reindex(strat.index).fillna(0.0)
            excess = (strat - bench).to_numpy(dtype=float)
            if len(excess) < 60:
                return None
            return (float(np.mean(excess) * 252 * 100),
                    self._newey_west_tstat(excess))
        except Exception:
            return None

    # ----------------------------------------------------------
    def toggle_strategy(self, name: str, enabled: bool):
        if name in self.strategies:
            self.strategies[name].enabled = enabled
            print(f"  [Orchestrator] {name} manually turned {'ON' if enabled else 'OFF'}")

    # ----------------------------------------------------------
    def run(self) -> dict:
        p = self.params

        # 1. Detect regime
        regime_result = self.regime_detector.detect(self.prices)
        primary       = regime_result["primary_regime"]
        all_regimes   = regime_result["all_regimes"]

        # 2. Get adaptive params for this regime
        adaptive_params = self.adaptive_engine.get(primary)

        # 3. Strategy on/off decisions
        rules = p.strategy_regime_rules

        for name, record in self.strategies.items():

            if not record.enabled:
                record.active        = False
                record.regime_reason = "Manually disabled"
                continue

            if name in (p.unallocatable_strategies or ()):
                record.active        = False
                record.regime_reason = "No execution path (spread/pair books not auto-executed)"
                continue

            # 2026-07-19: strict inequality let Sharpe exactly 0.0 through —
            # which is what an empty report or a zero-trade backtest registers
            # as. A strategy must show a POSITIVE risk-adjusted edge to earn
            # capital; "no evidence" is not evidence.
            if record.sharpe <= p.min_sharpe_to_allocate:
                record.active        = False
                record.regime_reason = f"Sharpe {record.sharpe:.2f} not above minimum {p.min_sharpe_to_allocate}"
                continue

            if record.max_drawdown > p.max_drawdown_to_allocate:
                record.active        = False
                record.regime_reason = (
                    f"Drawdown {record.max_drawdown*100:.1f}% above "
                    f"limit {p.max_drawdown_to_allocate*100:.0f}%"
                )
                continue

            # Benchmark-relative gate: beating cash is not an edge, beating
            # the universe you select from is. See OrchestratorParams.
            if p.require_benchmark_edge:
                if not record.measured:
                    record.active        = False
                    record.regime_reason = (
                        "No equity curve supplied — benchmark edge unmeasured"
                    )
                    continue
                if record.excess_tstat <= p.min_excess_tstat:
                    record.active        = False
                    record.regime_reason = (
                        f"Excess vs universe {record.excess_ann_pct:+.2f}%/yr "
                        f"t={record.excess_tstat:.2f} not above {p.min_excess_tstat:.1f}"
                    )
                    continue

            allowed_regimes = rules.get(name, list(MarketRegime))
            regime_ok       = any(r in allowed_regimes for r in all_regimes)

            if not regime_ok:
                record.active        = False
                record.regime_reason = f"Regime {primary.value} not in allowed list"
            else:
                record.active        = True
                record.regime_reason = f"Active — regime {primary.value} allowed"

        # 4. Allocate capital
        allocs = self.allocator.allocate(self.strategies)

        for name, record in self.strategies.items():
            record.allocated_pct     = allocs[name]
            record.allocated_capital = allocs[name] * p.total_capital

        # 5. Run correlation monitor + adjust allocations
        sharpes = {n: r.sharpe for n, r in self.strategies.items()}
        print("\n  [CorrelationMonitor] Running...")
        monitor_result = self.monitor.run(
            allocations   = allocs,
            sharpes       = sharpes,
            total_capital = p.total_capital,
        )
        adjusted_allocs = monitor_result["adjusted_allocations"]

        # Apply adjusted allocations back to strategy records
        for name, record in self.strategies.items():
            record.allocated_pct     = adjusted_allocs.get(name, allocs[name])
            record.allocated_capital = record.allocated_pct * p.total_capital

        # 6. Build allocation table
        rows = []
        for name, record in self.strategies.items():
            overrides = adaptive_params.get(name, {})
            rows.append({
                "Strategy":         name,
                "Enabled":          "✅" if record.enabled else "❌",
                "Active":           "✅" if record.active  else "❌",
                "Sharpe":           round(record.sharpe, 3),
                "Annual_Ret_%":     round(record.annual_return, 2),
                "Excess_vs_Univ_%": round(record.excess_ann_pct, 2) if record.measured else "—",
                "Excess_t":         round(record.excess_tstat, 2)   if record.measured else "—",
                "Max_DD_%":         round(record.max_drawdown * 100, 2),
                "Win_Rate_%":       round(record.win_rate, 2),
                "Allocation_%":     round(record.allocated_pct * 100, 2),
                "Capital_$":        round(record.allocated_capital, 2),
                "Adaptive_entry_z": overrides.get("entry_z", "—"),
                "Adaptive_size":    overrides.get("capital_per_trade", "—"),
                "Status":           record.regime_reason,
            })

        table = pd.DataFrame(rows).sort_values("Allocation_%", ascending=False)

        return {
            "primary_regime":    primary,
            "all_regimes":       all_regimes,
            "regime_metrics":    regime_result["metrics"],
            "strategies":        self.strategies,
            "allocation_table":  table,
            "adaptive_params":   adaptive_params,
            "monitor_result":    monitor_result,   # full correlation report
        }
