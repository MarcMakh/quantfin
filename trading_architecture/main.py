"""
Quantitative Trading System — Parallel Pipeline
================================================
Execution model:
  Wave A  (parallel) : Universe screener + Cointegration scan
  Wave B  (parallel) : All 9 strategies + Markov + Macro Overlay + Tail Hedge
  Wave C  (parallel) : Walk-Forward + Monte Carlo + ML Filter
  Wave D  (sequential): Portfolio Orchestrator + Cache save

Total wall-clock time reduced by ~60-70% vs sequential execution.
"""

import sys

# ── Console encoding guard ─────────────────────────────────────────────────
# Strategy reports print Unicode (→ ↑ ✅ etc.). The default Windows console
# code page (cp1252) raises UnicodeEncodeError on these, which previously
# crashed the whole pipeline mid-run. Force UTF-8 with safe replacement so a
# print can never abort the run.
for _stream in ("stdout", "stderr"):
    try:
        getattr(sys, _stream).reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import datetime
import pickle
import importlib
import functools
import concurrent.futures

import config   # single source of truth for all tunable parameters

from data_loader                import DataLoader, IBConfig, DEFAULT_UNIVERSE, UNIVERSE
from console_display            import (
    show_pipeline_start, show_wave_start,
    show_data_load, show_screener,
    show_mean_reversion, show_momentum, show_pairs_trading,
    show_volatility, show_stat_arb, show_expanded_mr,
    show_calendar_spread, show_carry, show_markov, show_macro,
    show_tail_risk, show_walk_forward, show_monte_carlo,
    show_ml_filter, show_orchestrator,
)
import time as _time
from cointegration              import CointegrationScanner
from universe_screener          import UniverseScreener,              UniverseScreenerParams
from mean_reversion_strategy    import MeanReversionStrategy,         MeanReversionParams
from backtest_engine            import BacktestEngine,                BacktestParams, MultiPairBacktester
from portfolio_orchestrator     import PortfolioOrchestrator,         OrchestratorParams, AdaptiveParamEngine
from momentum_strategy          import MomentumStrategy,              MomentumParams
from pairs_trading_strategy     import PairsTradingStrategy,          PairsTradingParams
from volatility_strategy        import VolatilityStrategy,            VolatilityParams
from stat_arb_strategy          import StatArbStrategy,               StatArbParams
from expanded_mean_reversion    import ExpandedMeanReversionStrategy, ExpandedMRParams
from markov_regime_model        import MarkovRegimeModel,             MarkovRegimeParams
from monte_carlo_engine         import MonteCarloEngine,              MonteCarloParams
from walk_forward_optimiser     import WalkForwardOptimiser,          WalkForwardParams
from calendar_spread_strategy   import CalendarSpreadStrategy,        CalendarSpreadParams
from ml_signal_filter           import MLSignalFilter,                MLFilterParams
from macro_overlay              import MacroOverlay,                  MacroOverlayParams
from carry_strategy             import CarryStrategy,                 CarryParams
from tail_risk_hedge            import TailRiskHedge,                 TailRiskParams


# ── Helpers ───────────────────────────────────────────────────────────────────

def apply_overrides(params_obj, overrides: dict):
    for key, value in overrides.items():
        if hasattr(params_obj, key):
            setattr(params_obj, key, value)
    return params_obj



def _pairs_leg_snapshot(pt_res, prices):
    """
    Snapshot of the chosen pairs-trading position for the execution layer:
    the best passing pair, its hedge ratio, current direction and latest leg
    prices. Returns None if no pair is currently active. Lets the execution
    engine translate the spread position into two-leg dollar orders.
    """
    if not pt_res:
        return None
    summary = pt_res.get("summary")
    strat   = pt_res.get("strategy")
    if summary is None or summary.empty or strat is None:
        return None
    passed = summary[summary["Passed"] == True]
    if passed.empty:
        return None
    best = passed.iloc[0]
    y, x = str(best.Asset_Y), str(best.Asset_X)
    if y not in prices.columns or x not in prices.columns:
        return None
    try:
        res = strat.run(y, x)
        pos_series = res.get("position")
        pos = (float(pos_series.dropna().iloc[-1])
               if pos_series is not None and not pos_series.dropna().empty else 0.0)
        if pos == 0.0:
            return None
        return {
            "asset_y": y, "asset_x": x,
            "beta":     float(best.Beta),
            "position": pos,
            "price_y":  float(prices[y].iloc[-1]),
            "price_x":  float(prices[x].iloc[-1]),
        }
    except Exception:
        return None


def _wave(label, futures_map):
    """
    Wait for all futures in a dict {name: Future} to complete.
    Returns {name: result_or_None}, printing per-task timing.
    Exceptions are caught per-task — one failure never kills the wave.
    """
    results = {}
    for name, fut in futures_map.items():
        try:
            results[name] = fut.result()
        except Exception as e:
            results[name] = None
            print(f"  [✗] {name}: {e}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  WAVE A RUNNERS  —  only need `prices`
# ══════════════════════════════════════════════════════════════════════════════

def run_screener(prices):
    params = UniverseScreenerParams(**config.SCREENER)
    return UniverseScreener(prices, params).run()


def run_cointegration(prices):
    return CointegrationScanner(prices).run_cointegration_scan()


# ══════════════════════════════════════════════════════════════════════════════
#  WAVE B RUNNERS  —  need `prices`, `bt_params`, `adaptive`
# ══════════════════════════════════════════════════════════════════════════════

def run_mean_reversion(prices, bt_params, adaptive):
    params = MeanReversionParams(**config.MEAN_REVERSION)
    apply_overrides(params, adaptive.get("mean_reversion", {}))
    strategy   = MeanReversionStrategy(prices, params)
    backtester = MultiPairBacktester(strategy, bt_params)
    bt_summary = backtester.run_all(passed_only=True)

    report = {}
    bt_result = {}
    if not bt_summary.empty:
        best = bt_summary.iloc[0]
        strat_result = strategy.run(best.Asset_Y, best.Asset_X)
        bt_result    = BacktestEngine(bt_params).run(strat_result)
        report       = bt_result["report"]

    return {"strategy": strategy, "bt_summary": bt_summary,
            "report": report, "bt_result": bt_result}


def run_momentum(prices, bt_params, adaptive):
    params = MomentumParams(**config.MOMENTUM)
    apply_overrides(params, adaptive.get("momentum", {}))
    strategy = MomentumStrategy(prices, params)
    summary  = strategy.run_all()
    cs_ranks = strategy.run_cross_sectional()

    report    = {}
    bt_result = {}
    if getattr(params, "use_cross_sectional_eval", False):
        # Evaluate momentum as the portfolio it actually trades (top-tercile
        # cross-sectional). This is the Sharpe the orchestrator sees — the
        # single-asset run below produced a noise Sharpe that disabled it.
        bt_result = strategy.run_cross_sectional_portfolio(bt_params)
        report    = bt_result["report"]
    elif not cs_ranks.empty:
        top_tickers = cs_ranks[cs_ranks["cs_signal"] == 1]["ticker"].tolist()
        top_ticker  = top_tickers[0] if top_tickers else cs_ranks.iloc[0]["ticker"]
        bt_input    = {
            "asset_y": top_ticker, "asset_x": "benchmark",
            "spread":  prices[top_ticker],
            "signals": strategy.get_backtest_signals(top_ticker).to_frame("position")
                       .assign(zscore=0, regime_ok=True, raw_signal=0),
        }
        bt_result = BacktestEngine(bt_params).run(bt_input)
        report    = bt_result["report"]

    return {"strategy": strategy, "summary": summary, "cs_ranks": cs_ranks,
            "report": report, "bt_result": bt_result}


def run_pairs(prices, bt_params, adaptive):
    params = PairsTradingParams(**config.PAIRS_TRADING)
    apply_overrides(params, adaptive.get("pairs_trading", {}))
    strategy = PairsTradingStrategy(prices, params)
    summary  = strategy.scan_all_pairs()

    report    = {}
    bt_result = {}
    best_pairs = summary[summary["Passed"] == True]
    if not best_pairs.empty:
        best      = best_pairs.iloc[0]
        bt_input  = strategy.get_backtest_input(best.Asset_Y, best.Asset_X)
        bt_result = BacktestEngine(bt_params).run(bt_input)
        report    = bt_result["report"]

    return {"strategy": strategy, "summary": summary,
            "report": report, "bt_result": bt_result}


def run_volatility(prices, bt_params, adaptive):
    params = VolatilityParams(**config.VOLATILITY)
    apply_overrides(params, adaptive.get("volatility", {}))
    strategy = VolatilityStrategy(prices, params)
    summary  = strategy.run_all()
    surface  = strategy.get_portfolio_vol_surface()

    report    = {}
    bt_result = {}
    if not summary.empty:
        ticker   = summary.iloc[0]["Ticker"]
        bt_input = {
            "asset_y": ticker, "asset_x": "vol_benchmark",
            "spread":  prices[ticker],
            "signals": strategy.get_backtest_signals(ticker).to_frame("position")
                       .assign(zscore=0, regime_ok=True, raw_signal=0),
        }
        bt_result = BacktestEngine(bt_params).run(bt_input)
        report    = bt_result["report"]

    return {"strategy": strategy, "summary": summary, "surface": surface,
            "report": report, "bt_result": bt_result}


def run_stat_arb(prices, bt_params, adaptive):
    params = StatArbParams(**config.STAT_ARB)
    apply_overrides(params, adaptive.get("stat_arb", {}))
    strategy   = StatArbStrategy(prices, params)
    stat_result = strategy.run()

    report    = {}
    bt_result = {}
    if stat_result["basket"]["long_legs"]:
        bt_input  = strategy.get_backtest_input(stat_result)
        bt_result = BacktestEngine(bt_params).run(bt_input)
        report    = bt_result["report"]

    return {"strategy": strategy, "stat_result": stat_result,
            "report": report, "bt_result": bt_result}


def run_expanded_mr(prices, bt_params, adaptive):
    params = ExpandedMRParams(**config.EXPANDED_MR)
    apply_overrides(params, adaptive.get("mean_reversion", {}))
    strategy = ExpandedMeanReversionStrategy(prices, params)
    summary  = strategy.run_all()
    pairs    = strategy.run_pairs()

    report    = {}
    bt_result = {}
    if not summary.empty:
        top_ticker = summary.iloc[0]["Ticker"]
        exp_result = strategy.run(top_ticker)
        bt_result  = BacktestEngine(bt_params).run(exp_result)
        report     = bt_result["report"]

    return {"strategy": strategy, "summary": summary, "pairs": pairs,
            "report": report, "bt_result": bt_result}


def run_calendar_spread(prices, bt_params, adaptive):
    params = CalendarSpreadParams(**config.CALENDAR_SPREAD)
    apply_overrides(params, adaptive.get("mean_reversion", {}))
    strategy = CalendarSpreadStrategy(prices, params)
    summary  = strategy.run_all()

    report    = {}
    bt_result = {}
    passing   = summary[summary["Passed"] == True] if not summary.empty else summary
    if not passing.empty:
        ticker    = passing.iloc[0]["Ticker"]
        res       = strategy.run(ticker)
        bt_result = BacktestEngine(bt_params).run(res)
        report    = bt_result["report"]

    return {"strategy": strategy, "summary": summary,
            "report": report, "bt_result": bt_result}


def run_carry(prices, bt_params, adaptive):
    strategy = CarryStrategy(prices, CarryParams(**config.CARRY))
    summary  = strategy.run_all()

    report    = {}
    bt_result = {}
    long_assets = summary[summary["Signal"] == 1] if not summary.empty else summary
    if not long_assets.empty:
        ticker    = long_assets.iloc[0]["Ticker"]
        res       = strategy.run(ticker)
        bt_result = BacktestEngine(bt_params).run(res)
        report    = bt_result["report"]

    return {"strategy": strategy, "summary": summary,
            "report": report, "bt_result": bt_result}


def run_markov(prices, current_regime):
    params = MarkovRegimeParams(**config.MARKOV)
    result = MarkovRegimeModel(prices, params).run(
        current_regime=current_regime.value
    )
    return result


def run_macro_overlay(prices):
    params = MacroOverlayParams(
        equity_tickers=[t for t in UNIVERSE.get("indices",[]) + UNIVERSE.get("tech",[])
                        + UNIVERSE.get("sectors",[]) if t in prices.columns][:6],
        bond_tickers  =[t for t in UNIVERSE.get("bonds",[])      if t in prices.columns],
        gold_tickers  =[t for t in UNIVERSE.get("commodities",[]) if t in prices.columns],
        verbose=False,
    )
    return MacroOverlay(prices, params).run()


def run_tail_hedge(prices):
    params = TailRiskParams(**config.TAIL_RISK)
    return TailRiskHedge(prices, params).run()


# ══════════════════════════════════════════════════════════════════════════════
#  WAVE C RUNNERS  —  need Wave B results
# ══════════════════════════════════════════════════════════════════════════════

def run_walk_forward(prices, bt_params, expanded_strategy):
    # Walk-forward-validate every strategy that has a param grid in
    # config.WFO_GRIDS. Window sizes scale with available history; all other
    # settings come from config.WALK_FORWARD. Returns {strategy_name: result}.
    #
    # Factories must be picklable so windows can run in worker processes
    # (ProcessPoolExecutor uses spawn): a class is picklable by reference and
    # functools.partial(BacktestEngine, bt_params) is too — lambdas are not.
    is_days  = min(252, max(120, len(prices) // 3))
    oos_days = min(63,  max(20,  len(prices) // 10))

    # Strategy → (factory class, base params) for each grid in WFO_GRIDS.
    registry = {
        "expanded_mr": (ExpandedMeanReversionStrategy, ExpandedMRParams()),
        "momentum":    (MomentumStrategy,              MomentumParams()),
    }

    backtest_factory = functools.partial(BacktestEngine, bt_params)
    results = {}
    for name, grid in config.WFO_GRIDS.items():
        if name not in registry:
            continue
        strategy_cls, base_params = registry[name]
        wf_params = WalkForwardParams(
            in_sample_days  = is_days,
            out_sample_days = oos_days,
            param_grid      = dict(grid),
            **config.WALK_FORWARD,
        )
        # `ticker` applies only to single-asset strategies (expanded_mr).
        # Momentum is detected as a cross-sectional portfolio strategy and
        # walk-forwarded on run_cross_sectional_portfolio — the path that
        # actually trades — so the ticker is ignored for it. See
        # walk_forward_optimiser._portfolio_eval.
        results[name] = WalkForwardOptimiser(wf_params).run(
            prices           = prices,
            base_params      = base_params,
            strategy_factory = strategy_cls,
            backtest_factory = backtest_factory,
            ticker           = prices.columns[0],
        )
    return results


def run_monte_carlo(bt_params, vol_result, mom_result, expanded_result):
    """Run MC on the three most data-complete equity curves."""
    mc_params = MonteCarloParams(**config.MONTE_CARLO)
    engine = MonteCarloEngine(mc_params)
    mc_out = {}

    for label, res in [("Volatility", vol_result),
                       ("Momentum",   mom_result),
                       ("Expanded_MR",expanded_result)]:
        try:
            ec = res.get("bt_result", {}) if res else {}
            ec_df = ec.get("equity_curve") if ec else None
            if ec_df is not None and not ec_df.empty:
                series = (ec_df.set_index("date")["equity"]
                          if "date" in ec_df.columns else ec_df["equity"])
                mc_out[label] = engine.run(series, strategy_name=label)
        except Exception:
            pass

    return mc_out


def run_ml_filter(prices, expanded_result):
    if not importlib.util.find_spec("sklearn"):
        return {"_status": "sklearn_missing"}

    strategy = expanded_result.get("strategy") if expanded_result else None
    if strategy is None:
        return {}

    ml_filter = MLSignalFilter(prices, MLFilterParams(**config.ML_FILTER))
    results = {}
    for ticker in prices.columns:
        try:
            raw = strategy.get_backtest_signals(ticker)
            if raw is not None:
                results[ticker] = ml_filter.train_and_filter(raw, ticker)
        except Exception:
            pass
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Ticker universe ────────────────────────────────────────────────────
    # DEFAULT_UNIVERSE: full 38-ticker curated liquid universe
    # PAIRS_EXCLUDED:   tickers excluded from pairs/MR strategies (VXX etc.)
    # Override here to run a subset:
    #   tickers = ["AAPL", "MSFT", "QQQ", "SPY", "TLT", "GLD"]
    tickers = DEFAULT_UNIVERSE

    # ── Interactive Brokers config ─────────────────────────────────────────
    # Connection settings live in config.IB (single source of truth). Ports are
    # derived from use_gateway/paper_trading: Gateway paper=4002, live=4001.
    ib_config = IBConfig(**config.IB)

    # ── Stage 1: Load data (must be first — everything depends on prices) ──
    show_pipeline_start()
    _t0 = _time.time()
    # Data source + window come from config.DATA (single source of truth).
    # Default mode "live" pulls split/dividend-adjusted bars from IB Gateway;
    # after the first run they're cached to csv_dir and read offline.
    loader = DataLoader(
        csv_dir    = config.DATA["csv_dir"],
        ib_config  = ib_config,
        start_date = config.DATA["start_date"],
        pre_filter = True,        # remove penny stocks / thin markets automatically
    )
    _mode  = config.DATA["mode"]
    prices = loader.load_data(tickers, mode=_mode)
    show_data_load(tickers, prices, mode=_mode)

    # ── Stage 2: Regime detection (must precede strategies) ────────────────
    show_wave_start("STAGE 2", "REGIME DETECTION")
    from portfolio_orchestrator import RegimeDetector
    orch_params = OrchestratorParams(**config.ORCHESTRATOR)
    # Risk profile (dashboard 🛡/🚀 toggle): growth raises the per-strategy
    # allocation cap at the orchestrator; conservative applies nothing, so
    # the pipeline stays bit-identical to the pre-profile system. Execution
    # knobs are overlaid separately in execution_engine.main().
    _profile   = config.active_risk_profile()
    _orch_over = {k: v for k, v in
                  getattr(config, "RISK_PROFILES", {}).get(_profile, {})
                  .get("orchestrator", {}).items() if hasattr(orch_params, k)}
    if _orch_over:
        import dataclasses as _dc
        orch_params = _dc.replace(orch_params, **_orch_over)
        print(f"  Risk profile {_profile.upper()}: "
              + ", ".join(f"{k}={v}" for k, v in sorted(_orch_over.items())))
    regime_info    = RegimeDetector(orch_params).detect(prices)
    current_regime = regime_info["primary_regime"]
    adaptive       = AdaptiveParamEngine().get(current_regime)

    bt_params = BacktestParams(**config.BACKTEST)
    apply_overrides(bt_params, adaptive.get("_backtest", {}))

    print(f"  Adaptive entry_z: {adaptive['mean_reversion'].get('entry_z')}")

    # ══════════════════════════════════════════════════════════════════════
    #  WAVE A — Screener + Cointegration scan (parallel, just need prices)
    # ══════════════════════════════════════════════════════════════════════
    show_wave_start("WAVE A", "SCREENER + COINTEGRATION — parallel")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        wave_a = _wave("Wave A", {
            "screener":      ex.submit(run_screener,      prices),
            "cointegration": ex.submit(run_cointegration, prices),
        })

    screen_result = wave_a["screener"]
    coint_results = wave_a["cointegration"]

    show_screener(screen_result, coint_results)

    # ══════════════════════════════════════════════════════════════════════
    #  WAVE B — All 9 strategies + Markov + Macro + Tail (parallel)
    # ══════════════════════════════════════════════════════════════════════
    show_wave_start("WAVE B", "ALL STRATEGIES — parallel")
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        wave_b = _wave("Wave B", {
            "mean_reversion":  ex.submit(run_mean_reversion, prices, bt_params, adaptive),
            "momentum":        ex.submit(run_momentum,        prices, bt_params, adaptive),
            "pairs":           ex.submit(run_pairs,           prices, bt_params, adaptive),
            "volatility":      ex.submit(run_volatility,      prices, bt_params, adaptive),
            "stat_arb":        ex.submit(run_stat_arb,        prices, bt_params, adaptive),
            "expanded_mr":     ex.submit(run_expanded_mr,     prices, bt_params, adaptive),
            "calendar_spread": ex.submit(run_calendar_spread, prices, bt_params, adaptive),
            "carry":           ex.submit(run_carry,           prices, bt_params, adaptive),
            "markov":          ex.submit(run_markov,          prices, current_regime),
            "macro_overlay":   ex.submit(run_macro_overlay,   prices),
            "tail_hedge":      ex.submit(run_tail_hedge,      prices),
        })

    # Unpack Wave B results cleanly
    mr_res   = wave_b["mean_reversion"]  or {}
    mom_res  = wave_b["momentum"]        or {}
    pt_res   = wave_b["pairs"]           or {}
    vol_res  = wave_b["volatility"]      or {}
    sa_res   = wave_b["stat_arb"]        or {}
    emr_res  = wave_b["expanded_mr"]     or {}
    cal_res  = wave_b["calendar_spread"] or {}
    car_res  = wave_b["carry"]           or {}
    markov_result = wave_b["markov"]     or {}
    macro_result  = wave_b["macro_overlay"] or {}
    tail_result   = wave_b["tail_hedge"] or {}

    # ── Wave B strategy display ───────────────────────────────────────────
    show_mean_reversion(mr_res)
    show_momentum(mom_res)
    show_pairs_trading(pt_res)
    show_volatility(vol_res)
    show_stat_arb(sa_res)
    show_expanded_mr(emr_res)
    show_calendar_spread(cal_res)
    show_carry(car_res)
    show_markov(markov_result)
    show_macro(macro_result)
    show_tail_risk(tail_result)

    # ══════════════════════════════════════════════════════════════════════
    #  WAVE C — Walk-Forward + Monte Carlo + ML Filter (parallel)
    # ══════════════════════════════════════════════════════════════════════
    show_wave_start("WAVE C", "WALK-FORWARD + MONTE CARLO + ML FILTER — parallel")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        wave_c = _wave("Wave C", {
            "walk_forward":  ex.submit(run_walk_forward,  prices, bt_params,
                                       emr_res.get("strategy")),
            "monte_carlo":   ex.submit(run_monte_carlo,   bt_params,
                                       vol_res, mom_res, emr_res),
            "ml_filter":     ex.submit(run_ml_filter,     prices, emr_res),
        })

    wfo_result  = wave_c["walk_forward"] or {}
    mc_results  = wave_c["monte_carlo"]  or {}
    ml_results  = wave_c["ml_filter"]   or {}

    show_walk_forward(wfo_result)

    show_monte_carlo(mc_results)

    show_ml_filter(ml_results)

    # ══════════════════════════════════════════════════════════════════════
    #  WAVE D — Orchestrator (needs ALL Wave B reports)
    # ══════════════════════════════════════════════════════════════════════
    show_wave_start("WAVE D", "PORTFOLIO ORCHESTRATOR — sequential")
    orch = PortfolioOrchestrator(prices, orch_params)

    # 2026-08-21 audit fix: the equity curve travels with the report so the
    # orchestrator can measure excess return over the equal-weight universe.
    # Without a curve a strategy is "unmeasured" and the benchmark gate fails
    # it closed — so every registration passes one where the strategy
    # produced one.
    def _curve(res):
        return (res.get("bt_result") or {}).get("equity_curve")

    orch.register_strategy("mean_reversion",  mr_res.get("report", {}),  enabled=True,
                           equity_curve=_curve(mr_res))
    orch.register_strategy("momentum",        mom_res.get("report", {}), enabled=True,
                           equity_curve=_curve(mom_res))
    orch.register_strategy("pairs_trading",   pt_res.get("report", {}),  enabled=True,
                           equity_curve=_curve(pt_res))
    orch.register_strategy("volatility",      vol_res.get("report", {}), enabled=True,
                           equity_curve=_curve(vol_res))
    orch.register_strategy("stat_arb",        sa_res.get("report", {}),  enabled=True,
                           equity_curve=_curve(sa_res))
    orch.register_strategy("calendar_spread", cal_res.get("report", {}),
                           enabled=bool(cal_res.get("report")),
                           equity_curve=_curve(cal_res))
    orch.register_strategy("carry",           car_res.get("report", {}),
                           enabled=bool(car_res.get("report")),
                           equity_curve=_curve(car_res))
    # 2026-07-19 audit fix: expanded_mr ran in Wave B and the execution layer
    # has full wiring for it (_DIRECTIONAL_SOURCES / _JUSTIFY_COLS), but it was
    # never registered here — so it could never earn an allocation and its
    # signals structurally never reached the book. It is the only strategy
    # that passed OOS walk-forward validation.
    orch.register_strategy("expanded_mr",     emr_res.get("report", {}),
                           enabled=bool(emr_res.get("report")),
                           equity_curve=_curve(emr_res))

    # Feed equity curves into correlation monitor
    def _feed_equity(name, res):
        try:
            ec = res.get("bt_result", {}).get("equity_curve")
            if ec is not None and not ec.empty:
                series = ec.set_index("date")["equity"] if "date" in ec.columns else ec["equity"]
                orch.monitor.update_equity(name, series)
        except Exception:
            pass

    _feed_equity("mean_reversion",  mr_res)
    _feed_equity("momentum",        mom_res)
    _feed_equity("volatility",      vol_res)
    _feed_equity("calendar_spread", cal_res)
    _feed_equity("carry",           car_res)
    _feed_equity("expanded_mr",     emr_res)

    # Feed momentum positions
    cs_ranks = mom_res.get("cs_ranks")
    if cs_ranks is not None and not cs_ranks.empty:
        orch.monitor.update_positions("momentum", {
            row["ticker"]: float(row["cs_signal"]) * 0.10
            for _, row in cs_ranks.iterrows()
        })

    orch_result = orch.run()
    monitor     = orch_result["monitor_result"]

    show_orchestrator(orch_result, monitor)

    # ── Save pipeline cache ────────────────────────────────────────────────
    show_wave_start("SAVING CACHE", "")

    cache = {
        "prices":           prices,
        "screen_result":    screen_result,
        "coint_results":    coint_results,
        "regime_info":      regime_info,
        "current_regime":   current_regime,
        # Momentum
        "mom_bt_result":    mom_res.get("bt_result"),
        "mom_signals":      mom_res.get("summary"),
        "mom_cs":           mom_res.get("cs_ranks"),
        # Volatility
        "vol_bt_result":    vol_res.get("bt_result"),
        "vol_signals":      vol_res.get("summary"),
        "vol_surface":      vol_res.get("surface"),
        # Expanded MR
        "expanded_bt":      emr_res.get("bt_result"),
        "expanded_summary": emr_res.get("summary"),
        # Calendar Spread
        "cal_bt_result":    cal_res.get("bt_result"),
        "cal_summary":      cal_res.get("summary"),
        # Carry
        "carry_bt_result":  car_res.get("bt_result"),
        "carry_summary":    car_res.get("summary"),
        # Overlays & models
        "markov_result":    markov_result,
        "macro_result":     macro_result,
        "tail_result":      tail_result,
        "ml_results":       ml_results,
        "wfo_result":       wfo_result,
        "mc_results":       mc_results,
        # Orchestrator
        "orch_result":      orch_result,
        "monitor":          monitor,
        # Pair/spread leg snapshots for the execution layer (single-name
        # strategies are reconstructed from the summaries above).
        "leg_snapshots":    {"pairs_trading": _pairs_leg_snapshot(pt_res, prices)},
        "timestamp":        datetime.datetime.now().isoformat(),
    }

    with open("pipeline_cache.pkl", "wb") as f:
        pickle.dump(cache, f)



if __name__ == "__main__":
    main()
