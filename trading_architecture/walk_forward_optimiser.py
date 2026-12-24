import pandas as pd
import numpy as np
import itertools
import hashlib
from dataclasses import dataclass, field
from typing import Optional, Callable
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
#  DEPLOYED-PATH DETECTION  (2026-08-21 audit)
# ============================================================
# The audit found the WFO validating a different strategy than the one that
# trades: it called strategy.run(prices.columns[0]) — single-asset momentum on
# QQQ — while the live book runs run_cross_sectional_portfolio(). The tested
# strategy failed 0/30 windows; the deployed one had no OOS result at all.
#
# The fix is deliberately a DETECTION rather than a flag: the condition below
# is the exact condition main.run_momentum uses to pick its evaluation path,
# so the validator now follows whatever main.py deploys and the two cannot
# silently drift apart again.

def _portfolio_eval(strategy, params) -> bool:
    """True when this strategy is deployed as a cross-sectional portfolio."""
    return (bool(getattr(params, "use_cross_sectional_eval", False))
            and hasattr(strategy, "run_cross_sectional_portfolio"))


def _portfolio_report(strategy, engine) -> dict:
    """Report for the portfolio path. Mirrors main.run_momentum exactly."""
    return strategy.run_cross_sectional_portfolio(engine.params).get("report", {})


def _curve_of(bt: dict) -> Optional[pd.Series]:
    """Equity series out of either engine's result shape."""
    ec = bt.get("equity_curve")
    if ec is None or (hasattr(ec, "empty") and ec.empty):
        return None
    if isinstance(ec, pd.DataFrame):
        return (ec.set_index("date")["equity"]
                if "date" in ec.columns else ec["equity"])
    return ec


def _report_from_curve(equity: pd.Series, bt_params, trades=None) -> dict:
    """
    Recompute a standard report over a TRIMMED equity curve.

    Needed because the OOS slice is run with a warmup prefix (see
    oos_warmup_days): the strategy must see prior bars to form an indicator,
    but performance may only be scored from the true OOS start. Metrics are
    curve-derived; trade stats come from the engine's trade list when there is
    one (filtered to exits inside the window) and from calendar months
    otherwise, which is what the cross-sectional portfolio counts anyway.
    """
    tpy = getattr(bt_params, "trading_days_per_year", 252)
    rf  = getattr(bt_params, "risk_free_rate", 0.05) / tpy
    eq  = pd.Series(equity).dropna()
    if len(eq) < 2 or eq.iloc[0] == 0:
        return {}

    r     = eq.pct_change(fill_method=None).dropna()
    total = eq.iloc[-1] / eq.iloc[0] - 1
    ann   = (1 + total) ** (tpy / len(eq)) - 1
    ex    = r - rf
    sharpe  = float(ex.mean() / ex.std() * np.sqrt(tpy)) if ex.std() > 0 else 0.0
    down    = ex[ex < 0]
    sortino = float(ex.mean() / down.std() * np.sqrt(tpy)) if len(down) and down.std() > 0 else 0.0
    maxdd   = float((1 - eq / eq.cummax()).max())

    # `trades is None` means the portfolio path (no trade list exists, so
    # count rebalance months). An EMPTY list is a real answer — the strategy
    # traded nothing in this window — and must report 0 trades so the
    # min_trades gate rejects it, not ~3 from falling through to months.
    if trades is not None:
        lo, hi = eq.index[0], eq.index[-1]
        inwin  = [t for t in trades if lo <= t.exit_date <= hi]
        wins   = [t for t in inwin if t.pnl > 0]
        losers = [t for t in inwin if t.pnl <= 0]
        n_tr   = len(inwin)
        win_pct = (len(wins) / n_tr * 100) if n_tr else 0.0
        lsum    = sum(t.pnl for t in losers)
        pf      = abs(sum(t.pnl for t in wins) / lsum) if lsum else (float("inf") if wins else 0.0)
    else:
        m      = (1 + r).resample("ME").prod() - 1
        n_tr   = int(len(m))
        wins   = m[m > 0]
        losers = m[m < 0]
        win_pct = (len(wins) / len(m) * 100) if len(m) else 0.0
        pf      = abs(wins.sum() / losers.sum()) if losers.sum() != 0 else (float("inf") if len(wins) else 0.0)

    return {
        "total_return_pct":   round(total * 100, 2),
        "annual_return_pct":  round(ann * 100, 2),
        "sharpe_ratio":       round(sharpe, 3),
        "sortino_ratio":      round(sortino, 3),
        "calmar_ratio":       round(ann / maxdd, 3) if maxdd > 0 else 0.0,
        "max_drawdown_pct":   round(maxdd * 100, 2),
        "total_trades":       n_tr,
        "win_rate_pct":       round(win_pct, 2),
        "profit_factor":      round(pf, 3) if np.isfinite(pf) else float("inf"),
        "final_capital":      round(float(eq.iloc[-1]), 2),
    }


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class WalkForwardParams:

    # --- Window structure ---
    in_sample_days:    int   = 252      # Training window (1 year)
    out_sample_days:   int   = 63       # Test window (1 quarter)
    step_days:         int   = 21       # How far to roll forward each iteration (~1 month)
    min_in_sample:     int   = 120      # Minimum in-sample days required to fit

    # --- Metric to optimise ---
    # "sharpe"       : maximise Sharpe ratio
    # "calmar"       : maximise Calmar ratio (return / max drawdown)
    # "profit_factor": maximise profit factor
    # "sortino"      : maximise Sortino ratio
    optimise_metric:   str   = "sharpe"

    # --- Minimum quality gates ---
    min_trades:        int   = 5        # Discard parameter sets with fewer trades
    min_sharpe:        float = 0.0      # Discard parameter sets below this Sharpe
    min_win_rate:      float = 0.30     # Discard below 30% win rate

    # --- Window warmup (2026-08-21 audit) ---
    # Bars of PRIOR history prepended to each window so indicators can form
    # before scoring begins. A 63-day OOS window is shorter than a 120-day
    # momentum ranking window, so without a prefix the strategy is still in
    # warmup for the entire test period and evaluates as 100% cash — which is
    # what made the momentum OOS numbers meaningless.
    #
    # Applied to the IN-SAMPLE window too, despite the name. Warming only the
    # OOS side leaves the IS score diluted by its own cold start (~150 cash
    # days inside a 252-day window deflate its Sharpe by roughly a third),
    # which inflates every OOS/IS efficiency ratio — the precise bias the
    # ratio exists to detect.
    #
    # No look-ahead either way: the prefix is strictly older data, and each
    # window is still scored only from its own start date. The strategy is
    # fitted on more context than in_sample_days implies, but never on data
    # from inside the window it is being tested on. 0 = original behaviour.
    oos_warmup_days:   int   = 0

    # --- Overfitting protection ---
    # Efficiency ratio = out-of-sample metric / in-sample metric
    # Good WFO: efficiency > 0.5 (OOS is at least 50% of IS performance)
    min_efficiency:    float = 0.50
    # In-sample score below which the efficiency ratio is treated as
    # undefined rather than computed (see _process_one_window).
    min_is_score:      float = 0.10

    # --- Parameter search space ---
    # Each key is a parameter name, value is list of candidates to test
    # These are applied to whichever params object is passed in
    param_grid: dict = field(default_factory=lambda: {
        "entry_z":       [1.5, 2.0, 2.5, 3.0],
        "exit_z":        [0.0, 0.25, 0.5],
        "stop_z":        [3.0, 3.5, 4.0, 4.5],
        "lookback_window": [40, 60, 80],
    })

    # --- Parallelism ---
    # Number of parallel workers for window processing.
    # -1 = use all available CPU cores. 1 = serial (for debugging).
    n_jobs:            int   = -1

    # Execution backend for the per-window work:
    #   "process" : ProcessPoolExecutor — true multi-core parallelism. Each
    #               window is CPU-bound (statsmodels/pandas hold the GIL), so
    #               this is the only mode that actually scales. Falls back to
    #               serial automatically if the pool cannot start.
    #   "thread"  : ThreadPoolExecutor — legacy; GIL-bound, usually SLOWER than
    #               serial for this workload. Kept only for comparison.
    #   "serial"  : single process, no pool overhead. Best for tiny jobs.
    executor:          str   = "process"

    # Cap on process workers (avoid spawning 20 interpreters for ~30 windows;
    # each spawn re-imports statsmodels/numba which costs ~2s). Effective
    # workers = min(max_workers, n_jobs, n_windows).
    max_workers:       int   = 8

    # --- Output ---
    verbose: bool = True


# ============================================================
#  WINDOW GENERATOR
# ============================================================

class WalkForwardWindowGenerator:
    """
    Produces in-sample / out-of-sample date window pairs by
    rolling a fixed-size window forward through time.

    Visual
    ------
    |--- IS1 ---|--- OOS1 ---|
          |--- IS2 ---|--- OOS2 ---|
                |--- IS3 ---|--- OOS3 ---|

    IS  = in-sample  : parameter fitting
    OOS = out-of-sample : parameter validation

    The step_days controls overlap between iterations.
    Smaller step = more windows = more data points for analysis.
    Larger step = less overlap = faster runtime.
    """

    def __init__(self, params: WalkForwardParams):
        self.p = params

    def generate(self, index: pd.DatetimeIndex) -> list[dict]:
        """
        Returns list of window dicts:
        { "is_start", "is_end", "oos_start", "oos_end", "window_id" }
        """
        p       = self.p
        dates   = index
        n       = len(dates)
        windows = []
        window_id = 0

        i = 0
        while True:
            is_start_idx  = i
            is_end_idx    = i + p.in_sample_days
            oos_start_idx = is_end_idx
            oos_end_idx   = oos_start_idx + p.out_sample_days

            if oos_end_idx > n:
                break

            if is_end_idx - is_start_idx < p.min_in_sample:
                i += p.step_days
                continue

            windows.append({
                "window_id":  window_id,
                "is_start":   dates[is_start_idx],
                "is_end":     dates[is_end_idx - 1],
                "oos_start":  dates[oos_start_idx],
                "oos_end":    dates[oos_end_idx - 1],
                "is_slice":   slice(is_start_idx,  is_end_idx),
                "oos_slice":  slice(oos_start_idx, oos_end_idx),
            })

            i += p.step_days
            window_id += 1

        return windows


# ============================================================
#  PARAMETER GRID SEARCH
# ============================================================

class ParameterGridSearch:
    """
    Exhaustive grid search over a parameter space on in-sample data.

    For each combination of parameters in param_grid:
    1. Applies the combination to a copy of the base params object
    2. Runs the strategy + backtest on in-sample data
    3. Scores against optimise_metric
    4. Returns the best combination and full results table

    Efficiency
    ----------
    Grid search is O(n_combinations × n_days).
    For large grids, consider pruning param_grid to 2–3 values per key.
    The default grid has 4×3×4×3 = 144 combinations — fast in Python.
    """

    def __init__(self, wf_params: WalkForwardParams):
        self.p = wf_params

    @staticmethod
    def _slice_hash(prices_is: pd.DataFrame) -> str:
        """Fast hash of a price slice for caching — avoids redundant ADF/Hurst."""
        arr = prices_is.values
        h   = hashlib.md5(arr.tobytes()).hexdigest()
        return h

    # Module-level cache shared across all grid search calls within a run
    _stats_cache: dict = {}

    def search(
        self,
        base_params:      object,
        prices_is:        pd.DataFrame,
        strategy_factory: Callable,
        backtest_factory: Callable,
        eval_from:        object = None,
    ) -> dict:
        # Pre-warm the strategy on this IS slice once so that ADF / Hurst /
        # OU calibration results are available in any internal cache the
        # strategy maintains.  The key insight: these calculations depend only
        # on the price slice, not on the param combo being tested.
        _key = self._slice_hash(prices_is)
        if _key not in ParameterGridSearch._stats_cache:
            try:
                # Run once with base params to populate any internal caches
                _warmup = strategy_factory(prices_is, base_params)
                if hasattr(_warmup, 'run'):
                    _warmup.run(prices_is.columns[0])
                ParameterGridSearch._stats_cache[_key] = True
            except Exception:
                ParameterGridSearch._stats_cache[_key] = False
        """
        Parameters
        ----------
        base_params      : strategy params dataclass (MeanReversionParams etc.)
        prices_is        : in-sample price DataFrame
        strategy_factory : callable(prices, params) → strategy instance
        backtest_factory : callable() → BacktestEngine instance

        Returns
        -------
        dict with best_params, best_score, results_df
        """
        p     = self.p
        grid  = p.param_grid
        keys  = list(grid.keys())
        vals  = list(grid.values())

        best_score  = -np.inf
        best_params = None
        best_ticker = None
        best_report = None
        rows        = []

        for combo in itertools.product(*vals):
            # Apply combination to a fresh copy of base_params
            trial_params = deepcopy(base_params)
            for key, val in zip(keys, combo):
                if hasattr(trial_params, key):
                    setattr(trial_params, key, val)

            try:
                strategy = strategy_factory(prices_is, trial_params)
                engine   = backtest_factory()

                # Cross-sectional portfolio strategies are ONE evaluation per
                # combo — there is no per-ticker loop, the whole universe is
                # the position. Must be checked before the run_all branch,
                # which momentum also satisfies.
                if _portfolio_eval(strategy, trial_params):
                    if eval_from is None:
                        rep = _portfolio_report(strategy, engine)
                    else:
                        _c = _curve_of(strategy.run_cross_sectional_portfolio(engine.params))
                        rep = (_report_from_curve(_c.loc[_c.index >= eval_from],
                                                  engine.params) if _c is not None else {})
                    score = self._score(rep)
                    rows.append({
                        **dict(zip(keys, combo)),
                        "ticker": "__portfolio__",
                        "score":  score,
                        **{k: rep.get(k, 0) for k in [
                            "sharpe_ratio", "calmar_ratio", "profit_factor",
                            "total_trades", "win_rate_pct", "max_drawdown_pct",
                        ]},
                    })
                    if score > best_score and self._passes_gates(rep):
                        best_score  = score
                        best_params = deepcopy(trial_params)
                        best_ticker = "__portfolio__"
                        best_report = rep

                # Run strategy on all pairs / single assets
                elif hasattr(strategy, "run_all"):
                    # Single-asset strategies
                    for ticker in prices_is.columns:
                        result = strategy.run(ticker)
                        if not result.get("passed_filters", True):
                            continue
                        bt   = engine.run(result)
                        if eval_from is None:
                            rep = bt["report"]
                        else:
                            _c  = _curve_of(bt)
                            rep = (_report_from_curve(_c.loc[_c.index >= eval_from],
                                                      engine.params, bt.get("trades") or [])
                                   if _c is not None else {})
                            if not rep:
                                continue
                        score = self._score(rep)
                        rows.append({
                            **dict(zip(keys, combo)),
                            "ticker": ticker,
                            "score":  score,
                            **{k: rep.get(k, 0) for k in [
                                "sharpe_ratio", "calmar_ratio", "profit_factor",
                                "total_trades", "win_rate_pct", "max_drawdown_pct",
                            ]},
                        })
                        if score > best_score and self._passes_gates(rep):
                            best_score  = score
                            best_params = deepcopy(trial_params)
                            best_ticker = ticker   # remember which asset won
                            best_report = rep      # reuse — skip the IS re-run

            except Exception as e:
                if p.verbose:
                    print(f"    [WFO] Grid search error: {e}")
                continue

        results_df = pd.DataFrame(rows)
        if not results_df.empty:
            results_df = results_df.sort_values("score", ascending=False)

        return {
            "best_params": best_params,
            "best_score":  round(best_score, 4) if best_score > -np.inf else None,
            "best_ticker": best_ticker,
            "best_report": best_report,
            "results_df":  results_df,
            "n_combos":    len(list(itertools.product(*vals))),
        }

    def _score(self, report: dict) -> float:
        m = self.p.optimise_metric
        if   m == "sharpe":        return report.get("sharpe_ratio",   -np.inf)
        elif m == "calmar":        return report.get("calmar_ratio",   -np.inf)
        elif m == "profit_factor": return report.get("profit_factor",  -np.inf)
        elif m == "sortino":       return report.get("sortino_ratio",  -np.inf)
        else:                      return report.get("sharpe_ratio",   -np.inf)

    def _passes_gates(self, report: dict) -> bool:
        p = self.p
        trades   = report.get("total_trades",  0)
        sharpe   = report.get("sharpe_ratio",  -999)
        win_rate = report.get("win_rate_pct",  0)
        return (
            trades   >= p.min_trades                    and
            (not np.isnan(sharpe) if sharpe else True)  and
            sharpe   >= p.min_sharpe                    and
            win_rate >= p.min_win_rate * 100
        )


# ============================================================
#  WALK-FORWARD RESULT
# ============================================================

@dataclass
class WalkForwardWindowResult:
    window_id:        int
    is_start:         object
    is_end:           object
    oos_start:        object
    oos_end:          object
    best_params:      object     # Fitted params for this window
    is_score:         float      # Best in-sample metric value
    oos_score:        float      # Out-of-sample metric value with fitted params
    efficiency:       float      # oos_score / is_score
    is_report:        dict       # Full in-sample backtest report
    oos_report:       dict       # Full out-of-sample backtest report
    passes_efficiency: bool      # Whether OOS/IS ratio meets threshold


# ============================================================
#  WALK-FORWARD OPTIMISER — MAIN CLASS
# ============================================================

class WalkForwardOptimiser:
    """
    Rolls a parameter fitting window through historical data and tests
    each fitted parameter set on the subsequent out-of-sample period.

    This answers the critical question every backtest ignores:
    "If I had fitted my parameters on data available at time T,
     would those parameters have worked on the next 3 months?"

    Pipeline per window
    -------------------
    1. Slice in-sample data
    2. Grid search → find best params on in-sample data
    3. Slice out-of-sample data
    4. Run strategy with fitted params on OOS data
    5. Record IS score, OOS score, efficiency ratio
    6. Roll forward by step_days and repeat

    Final output
    ------------
    - Per-window results table (IS score, OOS score, efficiency)
    - Recommended parameter set (most recent stable window)
    - Efficiency summary (average OOS/IS ratio across all windows)
    - Stability analysis (how much parameters change window-to-window)

    Usage
    -----
    optimiser = WalkForwardOptimiser(wf_params)
    result    = optimiser.run(
        prices           = prices,
        base_params      = MeanReversionParams(),
        strategy_factory = lambda p, params: MeanReversionStrategy(p, params),
        backtest_factory = lambda: BacktestEngine(BacktestParams()),
        ticker           = "AAPL",   # optional — for single-asset strategies
    )
    best_params = result["recommended_params"]
    """

    def __init__(self, params: Optional[WalkForwardParams] = None):
        self.p              = params or WalkForwardParams()
        self.window_gen     = WalkForwardWindowGenerator(self.p)
        self.grid_search    = ParameterGridSearch(self.p)

    # ----------------------------------------------------------
    def _process_one_window(self, w, prices_is, prices_oos,
                            base_params, strategy_factory, backtest_factory, ticker):
        """
        Process a single walk-forward window: grid-search params on the
        in-sample slice, then evaluate the fitted params in- and out-of-sample.

        Pure function of its inputs (no shared mutable state beyond the
        per-process diagnostic cache, which only ever returns identical
        values), so it is safe to run in a separate process or thread.
        Returns (window_id, WalkForwardWindowResult | None, message).
        """
        p = self.p

        is_search = self.grid_search.search(
            base_params      = base_params,
            prices_is        = prices_is,
            strategy_factory = strategy_factory,
            backtest_factory = backtest_factory,
            eval_from        = w.get("is_eval_from"),
        )

        if is_search["best_params"] is None:
            return w["window_id"], None, "No valid params found, skipping."

        fitted_params = is_search["best_params"]

        # Score IS and OOS on the SAME asset — the one whose result selected
        # these params during the grid search. Previously the efficiency ratio
        # divided OOS(first ticker) by IS(best ticker across the whole
        # universe), which compared two different instruments and made the
        # ratio (and the min_efficiency gate) meaningless. Falling back to the
        # caller-supplied ticker keeps single-asset/legacy callers working.
        eval_ticker = is_search.get("best_ticker") or ticker

        # The grid search already ran the winning (combo, ticker) on this IS
        # slice — its report is bit-identical to re-running _run_on_slice with
        # the fitted params, so reuse it. Fallback covers legacy callers.
        is_report  = is_search.get("best_report") or self._run_on_slice(
            prices_is, fitted_params, strategy_factory, backtest_factory, eval_ticker,
            eval_from=w.get("is_eval_from"),
        )
        # prices_oos carries oos_warmup_days of prior bars so indicators can
        # form; scoring starts at the true OOS boundary. Without the prefix a
        # 63-day OOS slice is pure warmup for a 120-day ranking window and
        # every strategy evaluates as 100% cash.
        oos_report = self._run_on_slice(
            prices_oos, fitted_params, strategy_factory, backtest_factory, eval_ticker,
            eval_from=w.get("oos_eval_from"),
        )

        is_score   = self._score(is_report)
        oos_score  = self._score(oos_report)
        # Efficiency is OOS/IS, so a near-zero in-sample score makes the ratio
        # explode and carry no information (observed: IS 0.003 → OOS 2.512 →
        # "efficiency" 837, which then dominated the average). Below the floor
        # the in-sample fit found no edge to decay from, so the ratio is
        # undefined — NaN, which fails the >= comparison and is skipped by the
        # nanmean in the summary rather than corrupting it.
        efficiency = (oos_score / is_score) if is_score >= p.min_is_score else float("nan")
        passes     = efficiency >= p.min_efficiency

        result = WalkForwardWindowResult(
            window_id         = w["window_id"],
            is_start          = w["is_start"],
            is_end            = w["is_end"],
            oos_start         = w["oos_start"],
            oos_end           = w["oos_end"],
            best_params       = fitted_params,
            is_score          = round(is_score,  4),
            oos_score         = round(oos_score, 4),
            efficiency        = round(efficiency, 4),
            is_report         = is_report,
            oos_report        = oos_report,
            passes_efficiency = passes,
        )
        msg = (f"IS={is_score:.3f} | OOS={oos_score:.3f} | "
               f"Eff={efficiency:.2f} {'✅' if passes else '❌'}")
        return w["window_id"], result, msg

    # ----------------------------------------------------------
    def run(
        self,
        prices:           pd.DataFrame,
        base_params:      object,
        strategy_factory: Callable,
        backtest_factory: Callable,
        ticker:           Optional[str] = None,
    ) -> dict:
        """
        Full walk-forward optimisation run.
        """
        p       = self.p
        windows = self.window_gen.generate(prices.index)

        if not windows:
            print("  [WFO] Not enough data to generate windows.")
            return self._empty_result()

        if p.verbose:
            print(f"\n  [WFO] {len(windows)} windows | "
                  f"IS={p.in_sample_days}d | OOS={p.out_sample_days}d | "
                  f"Step={p.step_days}d | Metric={p.optimise_metric}")

        # ── Determine worker count ───────────────────────────
        import os
        n_jobs = p.n_jobs if p.n_jobs > 0 else max(1, os.cpu_count() or 1)
        # Cap workers at number of windows (no point having more) and at
        # max_workers (each process spawn re-imports statsmodels/numba).
        n_jobs = max(1, min(n_jobs, p.max_workers, len(windows)))

        mode = getattr(p, "executor", "process")
        if mode == "process" and (n_jobs <= 1 or len(windows) <= 2):
            # Pool overhead not worth it for a handful of windows.
            mode = "serial"

        # Pre-slice each window's data so workers receive only what they need
        # (and so the full price frame is never re-pickled per window).
        def _with_warmup(key):
            """Window bars preceded by oos_warmup_days of PRIOR bars. Look-ahead
            free — the prefix is strictly older data, and scoring still starts
            at the window's own start date."""
            def f(w):
                s = w[key]
                if not p.oos_warmup_days:
                    return prices.iloc[s]
                return prices.iloc[max(0, s.start - p.oos_warmup_days):s.stop]
            return f

        _is_slice, _oos_slice = _with_warmup("is_slice"), _with_warmup("oos_slice")

        # Warmup is applied to BOTH windows, and both are scored from their
        # own start date. Warming only the OOS side would leave the in-sample
        # Sharpe diluted by its own cold-start period (~150 cash days inside a
        # 252-day window deflates it by roughly a third), which inflates every
        # efficiency ratio — the exact bias the ratio exists to detect.
        for w in windows:
            w["is_eval_from"]  = w["is_start"]  if p.oos_warmup_days else None
            w["oos_eval_from"] = w["oos_start"] if p.oos_warmup_days else None

        payloads = [
            (w, _is_slice(w), _oos_slice(w),
             base_params, strategy_factory, backtest_factory, ticker, p)
            for w in windows
        ]

        if p.verbose:
            print(f"  [WFO] Running {len(windows)} windows | "
                  f"backend={mode} | workers={n_jobs if mode != 'serial' else 1}")

        window_results_raw = {}

        def _collect(triple, w):
            wid, res, msg = triple
            if p.verbose:
                print(f"    Window {wid:>3} | "
                      f"IS: {w['is_start'].date()} → {w['is_end'].date()} | "
                      f"OOS: {w['oos_start'].date()} → {w['oos_end'].date()} → {msg}")
            if res is not None:
                window_results_raw[wid] = res

        if mode == "process":
            try:
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                    futures = {executor.submit(_wfo_run_window, pl): pl[0]
                               for pl in payloads}
                    for future in as_completed(futures):
                        _collect(future.result(), futures[future])
            except Exception as e:
                # Spawn / pickling failure → degrade gracefully to serial.
                if p.verbose:
                    print(f"  [WFO] Process pool unavailable ({e}); running serial")
                mode = "serial"
                window_results_raw = {}

        if mode == "thread":
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                futures = {executor.submit(_wfo_run_window, pl): pl[0]
                           for pl in payloads}
                for future in as_completed(futures):
                    _collect(future.result(), futures[future])

        if mode == "serial":
            for pl in payloads:
                _collect(_wfo_run_window(pl), pl[0])

        # Restore chronological order
        window_results = [window_results_raw[k] for k in sorted(window_results_raw)]

        if not window_results:
            return self._empty_result()

        # ── Aggregate results ────────────────────────────────
        summary_df     = self._build_summary(window_results)
        recommended    = self._recommend_params(window_results)
        stability      = self._param_stability(window_results)
        # nanmean: windows whose IS score was too small to divide by report
        # efficiency as NaN and are skipped here (they still count as
        # non-passes in pass_rate — an IS fit with no edge is not a success).
        _effs = [r.efficiency for r in window_results]
        avg_efficiency = (float(np.nanmean(_effs))
                          if np.any(np.isfinite(_effs)) else 0.0)
        pass_rate      = np.mean([r.passes_efficiency for r in window_results])

        if p.verbose:
            print(f"\n  [WFO] Avg efficiency: {avg_efficiency:.3f} | "
                  f"Pass rate: {pass_rate*100:.0f}% | "
                  f"Recommended params from window {recommended['window_id']}")

        return {
            "window_results":    window_results,
            "summary_df":        summary_df,
            "recommended_params": recommended["params"],
            "recommended_window": recommended["window_id"],
            "avg_efficiency":    round(avg_efficiency, 4),
            "pass_rate":         round(pass_rate, 4),
            "param_stability":   stability,
            "n_windows":         len(window_results),
        }

    # ----------------------------------------------------------
    def _run_on_slice(
        self,
        prices:           pd.DataFrame,
        params:           object,
        strategy_factory: Callable,
        backtest_factory: Callable,
        ticker:           Optional[str],
        eval_from:        object = None,
    ) -> dict:
        """
        Runs strategy + backtest on a price slice, returns report.

        eval_from : when set, `prices` carries a warmup prefix and the report
            is recomputed over bars from this date onward only. Leaving it
            None preserves the original behaviour exactly.
        """
        try:
            strategy = strategy_factory(prices, params)
            engine   = backtest_factory()

            # Portfolio strategies bypass the ticker entirely (the "ticker"
            # carried through from the IS search is the __portfolio__
            # sentinel). Checked first so the deployed path always wins.
            if _portfolio_eval(strategy, params):
                if eval_from is None:
                    return _portfolio_report(strategy, engine)
                bt = strategy.run_cross_sectional_portfolio(engine.params)
                curve = _curve_of(bt)
                if curve is None:
                    return {}
                return _report_from_curve(curve.loc[curve.index >= eval_from],
                                          engine.params)

            if ticker and ticker in prices.columns:
                result = strategy.run(ticker)
            elif hasattr(strategy, "run_all"):
                # Use first ticker as representative
                result = strategy.run(prices.columns[0])
            else:
                return {}

            if not result.get("passed_filters", True):
                return {}

            bt = engine.run(result)
            if eval_from is None:
                return bt.get("report", {})

            curve = _curve_of(bt)
            if curve is None:
                return {}
            return _report_from_curve(curve.loc[curve.index >= eval_from],
                                      engine.params, bt.get("trades") or [])

        except Exception as e:
            if self.p.verbose:
                print(f"\n    [WFO] Slice run error: {e}")
            return {}

    # ----------------------------------------------------------
    def _score(self, report: dict) -> float:
        m = self.p.optimise_metric
        return report.get(
            {"sharpe":        "sharpe_ratio",
             "calmar":        "calmar_ratio",
             "profit_factor": "profit_factor",
             "sortino":       "sortino_ratio"}.get(m, "sharpe_ratio"),
            0.0
        )

    # ----------------------------------------------------------
    def _build_summary(self, results: list[WalkForwardWindowResult]) -> pd.DataFrame:
        rows = []
        for r in results:
            rows.append({
                "Window":     r.window_id,
                "IS_Start":   r.is_start.date(),
                "IS_End":     r.is_end.date(),
                "OOS_Start":  r.oos_start.date(),
                "OOS_End":    r.oos_end.date(),
                "IS_Score":   r.is_score,
                "OOS_Score":  r.oos_score,
                "Efficiency": r.efficiency,
                "Passes":     "✅" if r.passes_efficiency else "❌",
                "IS_Trades":  r.is_report.get("total_trades",  0),
                "OOS_Trades": r.oos_report.get("total_trades", 0),
                "IS_Sharpe":  r.is_report.get("sharpe_ratio",  0),
                "OOS_Sharpe": r.oos_report.get("sharpe_ratio", 0),
                "IS_DD_%":    r.is_report.get("max_drawdown_pct",  0),
                "OOS_DD_%":   r.oos_report.get("max_drawdown_pct", 0),
            })
        return pd.DataFrame(rows)

    # ----------------------------------------------------------
    def _recommend_params(self, results: list[WalkForwardWindowResult]) -> dict:
        """
        Returns the most recently fitted params that passed efficiency threshold.
        Falls back to the highest OOS score if none passed.
        """
        passing = [r for r in results if r.passes_efficiency]
        if passing:
            rec = passing[-1]   # most recent passing window
        else:
            rec = max(results, key=lambda r: r.oos_score)

        return {"window_id": rec.window_id, "params": rec.best_params}

    # ----------------------------------------------------------
    def _param_stability(self, results: list[WalkForwardWindowResult]) -> dict:
        """
        Measures how stable the optimal parameters are across windows.
        High instability = parameters are overfitting to each specific window.
        Low instability  = robust parameters that work consistently.
        """
        p         = self.p
        stability = {}

        for key in p.param_grid.keys():
            vals = []
            for r in results:
                if r.best_params and hasattr(r.best_params, key):
                    vals.append(getattr(r.best_params, key))
            if not vals:
                continue
            if all(isinstance(v, (int, float, np.integer, np.floating))
                   and not isinstance(v, bool) for v in vals):
                mean, std = float(np.mean(vals)), float(np.std(vals))
                stability[key] = {
                    "mean":   round(mean, 4),
                    "std":    round(std,  4),
                    "min":    min(vals),
                    "max":    max(vals),
                    "stable": std < abs(mean) * 0.3,   # std < 30% of mean
                }
            else:
                # Categorical knobs (e.g. cs_score_mode) have no mean or std.
                # Stability is instead "how often does the walk-forward keep
                # picking the same one" — the same question the numeric branch
                # asks, phrased for a label. Threshold matches the numeric
                # branch's spirit: a clear majority, not a coin flip.
                counts = {}
                for v in vals:
                    counts[v] = counts.get(v, 0) + 1
                top, n_top = max(counts.items(), key=lambda kv: kv[1])
                stability[key] = {
                    "mean":   top,                        # modal choice
                    "std":    f"{n_top}/{len(vals)}",     # how often it won
                    "min":    min(counts, key=str),
                    "max":    max(counts, key=str),
                    "stable": n_top / len(vals) >= 0.70,
                }

        return stability

    # ----------------------------------------------------------
    def _empty_result(self) -> dict:
        return {
            "window_results":     [],
            "summary_df":         pd.DataFrame(),
            "recommended_params": None,
            "recommended_window": None,
            "avg_efficiency":     0.0,
            "pass_rate":          0.0,
            "param_stability":    {},
            "n_windows":          0,
        }


# ============================================================
#  TOP-LEVEL WINDOW WORKER  (picklable — required for ProcessPoolExecutor)
# ============================================================

def _wfo_run_window(payload):
    """
    Module-level entry point for processing one walk-forward window.

    ProcessPoolExecutor on Windows uses 'spawn', which pickles the target
    callable and its arguments — so the worker MUST be a top-level function
    (a closure or bound method would not pickle). Reconstructs a lightweight
    optimiser from the params and delegates to _process_one_window. Also used
    by the thread and serial backends so all three share one code path.
    """
    (w, prices_is, prices_oos, base_params,
     strategy_factory, backtest_factory, ticker, wf_params) = payload
    optimiser = WalkForwardOptimiser(wf_params)
    return optimiser._process_one_window(
        w, prices_is, prices_oos, base_params,
        strategy_factory, backtest_factory, ticker,
    )
