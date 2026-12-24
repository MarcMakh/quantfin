"""
test_suite.py
=============
Regression tests that lock in the system's correct behaviour before parameter
tuning / paper trading starts changing things.

Run:
    python test_suite.py        # plain runner, no dependencies
    pytest test_suite.py        # also works (functions are named test_*)

Notes
-----
* Uses the repo's data/raw CSVs (read directly via the now-robust loader), so
  no network is needed.
* The equity hashes in test_backtest_determinism are specific to this
  environment's numpy/statsmodels/numba versions. If you upgrade those and a
  hash changes (but run-to-run is still stable), re-baseline the constants.
"""

import io, contextlib, hashlib, functools
import numpy as np
import pandas as pd

TICKERS = ["AAPL", "GLD", "QQQ", "SP500", "TLT", "XLF"]
RAW_DIR = "data/raw"


# ── helpers ────────────────────────────────────────────────────────────────
def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

def _hash_series(s):
    b = np.ascontiguousarray(np.nan_to_num(s.values.astype(float), nan=-9.99e9)).tobytes()
    return hashlib.blake2b(b, digest_size=12).hexdigest()

def _load():
    from data_loader import DataLoader
    return _quiet(DataLoader(csv_dir=RAW_DIR, start_date="2016-01-01",
                             pre_filter=True).load_data, TICKERS, mode="csv")

def _adaptive(prices):
    from portfolio_orchestrator import RegimeDetector, OrchestratorParams, AdaptiveParamEngine
    import config
    regime = _quiet(RegimeDetector(OrchestratorParams(**config.ORCHESTRATOR)).detect, prices)["primary_regime"]
    return AdaptiveParamEngine().get(regime)


# ── tests ──────────────────────────────────────────────────────────────────
def test_config_loads():
    """Every config dict constructs its dataclass without error."""
    import config
    from backtest_engine import BacktestParams
    from portfolio_orchestrator import OrchestratorParams
    from universe_screener import UniverseScreenerParams
    from momentum_strategy import MomentumParams
    from expanded_mean_reversion import ExpandedMRParams
    BacktestParams(**config.BACKTEST)
    OrchestratorParams(**config.ORCHESTRATOR)
    UniverseScreenerParams(**config.SCREENER)
    MomentumParams(**config.MOMENTUM)
    ExpandedMRParams(**config.EXPANDED_MR)
    assert set(config.WFO_GRIDS) >= {"expanded_mr", "momentum"}


def test_backtest_determinism():
    """Core strategy equity curves match known-good baselines (regression guard)."""
    import main as M
    from backtest_engine import BacktestParams
    import config
    prices = _load()
    bt = BacktestParams(**config.BACKTEST)
    adaptive = _adaptive(prices)
    # Re-baselined 2026-07-03: cash_interest=True (T-bill sweep on idle cash)
    # deliberately changed every equity curve. Verified stable across runs.
    baselines = {
        # momentum re-baselined 2026-07-08: now evaluated as its cross-sectional
        # PORTFOLIO (top tercile) not a single-asset run — the fix that gives it
        # a meaningful Sharpe. Verified stable across runs.
        "momentum":    ("65c810e4646085a82aa3730c", M.run_momentum),
        "volatility":  ("9759d85ea93ea3490f24e471", M.run_volatility),
        # expanded_mr re-baselined 2026-07-19: combiner votes on stateful
        # rsi_position/bb_position (real exits) instead of raw entry signals.
        "expanded_mr": ("92b918e5814c238fae68df2e", M.run_expanded_mr),
        # carry re-baselined 2026-07-19: priors-only ranking (the SLV fix —
        # restrict_to_priors + prior_weight=1.0 + momentum_clamp).
        "carry":       ("5eee4c168591177e5f293625", M.run_carry),
    }
    for name, (want, fn) in baselines.items():
        res = _quiet(fn, prices, bt, adaptive)
        got = _hash_series(res["bt_result"]["equity_curve"]["equity"])
        assert got == want, f"{name} equity changed: {got} != {want}"


def test_pairs_kernel_matches_fallback():
    """Numba pairs kernel produces identical positions to the Python fallback."""
    import pairs_trading_strategy as P
    prices = _load()
    params = P.PairsTradingParams()
    cons, gen = P.PairsSpreadConstructor(params), P.PairsSignalGenerator(params)
    for y, x in [("QQQ", "SP500"), ("AAPL", "XLF"), ("GLD", "TLT")]:
        sdf = cons.build(prices[y], prices[x])
        kernel = gen.generate(sdf)["position"].to_numpy()
        P._NUMBA = False
        py = gen.generate(sdf)["position"].to_numpy()
        P._NUMBA = True
        assert np.array_equal(kernel, py), f"pairs kernel != fallback for {y}/{x}"


def test_coint_cache_matches_statsmodels():
    """Cached cointegration equals a direct statsmodels.coint call."""
    from stat_cache import cached_coint
    from statsmodels.tsa.stattools import coint as raw
    prices = _load()
    for y, x in [("QQQ", "SP500"), ("AAPL", "TLT")]:
        c = cached_coint(prices[y], prices[x])
        r = raw(prices[y], prices[x])
        assert abs(c[1] - r[1]) < 1e-12 and abs(c[0] - r[0]) < 1e-12


def test_screener_small_universe_gating():
    """At 6 tickers the scaling paths are gated off: all pairs tested, Johansen no-op."""
    import config
    from universe_screener import CointegrationScreener, UniverseScreenerParams
    prices = _load()
    scr = CointegrationScreener(UniverseScreenerParams(**config.SCREENER))
    df = _quiet(scr.screen, prices)
    assert len(df) == 15, f"expected all 15 pairs tested, got {len(df)}"
    qqq_sp = df[((df.Asset_Y == "QQQ") & (df.Asset_X == "SP500"))]["Coint_Pvalue"].iloc[0]
    assert abs(qqq_sp - 0.0722) < 0.01, "coint p-value drifted from baseline"


def test_stat_cache_adfuller_matches_statsmodels():
    """Cached ADF equals a direct statsmodels.adfuller call (both call sites' arg styles)."""
    from stat_cache import cached_adfuller
    from statsmodels.tsa.stattools import adfuller as raw
    prices = _load()
    for t in ["QQQ", "AAPL"]:
        s = prices[t].dropna()
        c, r = cached_adfuller(s), raw(s)
        assert c[0] == r[0] and c[1] == r[1]
        assert cached_adfuller(s)[1] == r[1]                     # hit path
        c2 = cached_adfuller(s, regression="c")                  # calendar-style call
        assert c2[0] == r[0] and c2[1] == r[1]


def test_multipair_process_equals_serial():
    """MultiPairBacktester process pool == serial (bit-identical) on a synthetic universe."""
    import config
    from backtest_engine import BacktestParams, MultiPairBacktester
    from mean_reversion_strategy import MeanReversionStrategy, MeanReversionParams
    rng = np.random.default_rng(11); T = 700
    base = np.cumsum(rng.normal(0, 0.01, T))
    cols = {}
    for i in range(13):                       # 13 tickers → 78 pairs > 64 gate
        ar, eps = np.zeros(T), rng.normal(0, 0.02, T)
        for t in range(1, T):
            ar[t] = 0.92 * ar[t - 1] + eps[t]
        cols[f"S{i:02d}"] = 100 * np.exp(base + ar)
    px = pd.DataFrame(cols, index=pd.bdate_range("2021-01-01", periods=T))
    def run(jobs):
        bt = BacktestParams(**{**config.BACKTEST, "mpb_n_jobs": jobs})
        strat = MeanReversionStrategy(px, MeanReversionParams(**config.MEAN_REVERSION))
        return _quiet(MultiPairBacktester(strat, bt).run_all, passed_only=False)
    pd.testing.assert_frame_equal(run(1), run(-1), check_exact=True)


def test_screener_process_equals_serial():
    """On a synthetic large universe, the process pool == serial (bit-identical)."""
    import config
    from universe_screener import UniverseScreener, UniverseScreenerParams
    rng = np.random.default_rng(7); T, k = 1200, 4
    facs = rng.normal(0, 0.01, (T, k))
    cols = {}
    for i in range(26):
        load = rng.normal(0, 1, k)
        cols[f"S{i:02d}"] = 100 * np.exp(np.cumsum(facs @ load * 0.5 + rng.normal(0, 0.008, T)))
    px = pd.DataFrame(cols, index=pd.bdate_range("2020-01-01", periods=T))
    def run(jobs):
        p = UniverseScreenerParams(**{**config.SCREENER, "screen_n_jobs": jobs, "verbose": False})
        return _quiet(UniverseScreener(px, p).run)["pair_ranking"]
    assert _hash_series(run(1).set_index(["Asset_Y", "Asset_X"])["Coint_Pvalue"]) == \
           _hash_series(run(-1).set_index(["Asset_Y", "Asset_X"])["Coint_Pvalue"])


def test_wfo_efficiency_basis_consistent():
    """WFO scores IS and OOS on the same ticker (IS_Score == IS_Sharpe)."""
    import config
    from backtest_engine import BacktestParams, BacktestEngine
    from momentum_strategy import MomentumStrategy, MomentumParams
    from walk_forward_optimiser import WalkForwardOptimiser, WalkForwardParams
    prices = _load()
    bt = BacktestParams(**config.BACKTEST)
    wf = WalkForwardParams(in_sample_days=252, out_sample_days=63, step_days=126,
                           min_trades=0, min_sharpe=-1e9, min_win_rate=0.0,
                           optimise_metric="sharpe", executor="serial",
                           param_grid=dict(config.WFO_GRIDS["momentum"]), verbose=False)
    res = _quiet(WalkForwardOptimiser(wf).run, prices=prices, base_params=MomentumParams(),
                 strategy_factory=MomentumStrategy,
                 backtest_factory=functools.partial(BacktestEngine, bt),
                 ticker=prices.columns[0])
    assert res["n_windows"] > 0
    df = res["summary_df"]
    assert ((df["IS_Score"] - df["IS_Sharpe"]).abs() < 1e-9).all()


def test_execution_config_never_live_armed():
    """config can arm PAPER, but the real-money combo must fail this suite.

    Going live is a conscious act: it requires editing config.IB
    (paper_trading=False) AND config.EXECUTION (allow_live_money=True) AND
    this test — three files, no accidents.
    """
    import config
    from execution_engine import ExecutionParams
    p = ExecutionParams(**config.EXECUTION)          # constructs cleanly
    live_armed = (not config.IB["paper_trading"]) and p.allow_live_money
    assert not live_armed, "config is armed for REAL MONEY — deliberate? Edit this test too."
    assert not p.allow_live_money, "allow_live_money must stay False until go-live."


def test_execution_sell_conditions():
    """Risk exits: stop-loss / take-profit / trailing stop, shorts included."""
    from execution_engine import ExecutionParams, apply_sell_conditions
    p = ExecutionParams(stop_loss_pct=0.08, take_profit_pct=0.20,
                        trailing_stop_pct=0.06, trailing_arm_pct=0.05)
    tgt   = {"AAA": 100, "BBB": -50, "CCC": 100, "DDD": 100, "TRL": 100, "TRU": 100}
    cur   = {"AAA": 100, "BBB": -50, "CCC": 100, "DDD": 100, "EEE": 10,
             "TRL": 100, "TRU": 100}
    cost  = {"AAA": 100.0, "BBB": 100.0, "CCC": 100.0, "DDD": 100.0,
             "TRL": 100.0, "TRU": 100.0}                       # EEE: no cost
    px    = {"AAA": 91.0,   # long  −9%  → stop-loss
             "BBB": 109.0,  # short −9% (price rose) → stop-loss
             "CCC": 121.0,  # long +21% → take-profit
             "DDD": 95.0,   # long  −5% → keep
             "EEE": 50.0,
             "TRL": 107.0,  # peaked at 115 (armed), gave back 7% → trailing exit
             "TRU": 101.0}  # peaked at 103 (< arm 5%) → trail not armed → keep
    marks = {"TRL": 115.0, "TRU": 103.0, "GONE": 42.0}         # GONE: closed position
    out, exits, marks2 = apply_sell_conditions(tgt, cur, cost, px, p, marks)
    assert out["AAA"] == 0 and out["BBB"] == 0 and out["CCC"] == 0
    assert out["DDD"] == 100 and out["TRU"] == 100             # untouched
    assert out["TRL"] == 0                                     # trail fired
    reasons = {x["ticker"]: x["reason"] for x in exits}
    assert "stop-loss" in reasons["AAA"] and "stop-loss" in reasons["BBB"]
    assert "take-profit" in reasons["CCC"] and "trailing-stop" in reasons["TRL"]
    assert "DDD" not in reasons and "TRU" not in reasons
    assert marks2["TRL"] == 115.0 and "GONE" not in marks2     # kept peak; pruned
    assert marks2["CCC"] == 121.0                              # seeded at cost, ratcheted
    out2, exits2, _ = apply_sell_conditions(tgt, cur, cost, px,
                                            ExecutionParams(risk_exits_enabled=False))
    assert out2 == tgt and not exits2                          # master switch off


def test_execution_approval_gate():
    """Categories: protective orders auto (veto-able); strategy orders opt-in."""
    import json, tempfile, os, datetime
    from execution_engine import Order, classify_order, load_decisions
    entry = Order("GOOGL", "BUY", 68, 366.0, 24888.0, 545, 0)    # 0→545
    add   = Order("SLV", "BUY", 100, 56.0, 5600.0, 500, 400)     # 400→500
    sexit = Order("GLD", "SELL", 50, 310.0, 15500.0, 0, 50)      # 50→0
    trim  = Order("XLK", "SELL", 10, 250.0, 2500.0, 40, 50)      # 50→40
    stop  = Order("AAA", "SELL", 10, 100.0, 1000.0, 0, 10)
    assert classify_order(entry) == ("strategy entry", False)
    assert classify_order(add)   == ("position increase", False)
    assert classify_order(sexit) == ("signal exit", False)
    assert classify_order(trim)  == ("rebalance trim", False)
    assert classify_order(stop, {"AAA": "stop-loss -9.1%"}) == ("stop-loss exit", True)
    assert classify_order(stop, {"AAA": "trailing-stop +8.1% (peak +15.0%)"}) \
        == ("trailing-stop exit", True)
    assert classify_order(sexit, {}, derisk="brake") == ("drawdown brake", True)
    assert classify_order(sexit, {}, derisk="regime") == ("de-risk reduction", True)
    assert classify_order(entry, {}, derisk="regime") == ("strategy entry", False)
    assert classify_order(entry, flatten=True) == ("manual flatten", True)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "decisions.json")
        assert load_decisions(path) == {}                        # missing → none
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"timestamp": datetime.datetime.now().isoformat(),
                       "decisions": [
                           {"ticker": "GOOGL", "action": "BUY", "allow": True},
                           {"ticker": "AAA", "action": "SELL", "allow": False}]}, f)
        d = load_decisions(path)
        assert d[("GOOGL", "BUY")] is True                       # tick → allow
        assert d[("AAA", "SELL")] is False                       # untick → veto
        stale = (datetime.datetime.now()
                 - datetime.timedelta(hours=48)).isoformat()
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"timestamp": stale,
                       "decisions": [{"ticker": "X", "action": "BUY",
                                      "allow": True}]}, f)
        assert load_decisions(path) == {}                        # stale → ignored


def test_orchestrator_allocation_cap_binds():
    """A dominant strategy is capped post-normalisation (not renormalised over)."""
    from portfolio_orchestrator import (CapitalAllocator, OrchestratorParams,
                                         StrategyRecord)
    p = OrchestratorParams(allocation_method="sharpe",
                           max_allocation_per_strategy=0.40,
                           min_allocation_per_strategy=0.05)
    def rec(sh):
        return StrategyRecord(name="x", sharpe=sh, active=True)
    strat = {"carry": rec(3.0), "a": rec(0.0), "b": rec(0.0), "c": rec(0.0)}
    allocs = CapitalAllocator(p).allocate(strat)
    assert allocs["carry"] <= 0.40 + 1e-9, f"cap violated: {allocs['carry']}"
    assert abs(sum(allocs.values()) - 1.0) < 1e-9              # normalised
    assert all(v >= 0.05 - 1e-9 for v in allocs.values())      # floor holds
    # 2026-07-19: the cap BINDS even for a sole active strategy — the
    # remainder stays in cash. (Previously the infeasibility fallback handed
    # a single survivor 100% straight through the documented cap, which
    # silently doubled deployment once honest gating made single-active the
    # normal state.)
    one = CapitalAllocator(p).allocate({"solo": rec(2.0)})
    assert abs(one["solo"] - 0.40) < 1e-9, f"solo cap violated: {one['solo']}"


def test_execution_capital_tiers():
    """Allocation knobs adapt to live NAV; disabled/offline = unchanged."""
    import config
    from execution_engine import ExecutionParams, apply_capital_tier
    p = ExecutionParams(**config.EXECUTION)
    for nav, want_w, want_churn in [(5_000, 0.34, 0.020), (24_000, 0.25, 0.015),
                                    (99_000, 0.20, 0.010), (1_000_000, 0.20, 0.005)]:
        q, tier = apply_capital_tier(p, nav)
        assert q.max_position_weight == want_w and q.rebalance_threshold == want_churn, \
            f"nav={nav}: got {q.max_position_weight}/{q.rebalance_threshold}"
    q, tier = apply_capital_tier(p, None)                     # offline → unchanged
    assert tier == "default" and q.max_position_weight == p.max_position_weight
    q, _ = apply_capital_tier(ExecutionParams(), 5_000)       # dataclass default: off
    assert q.max_position_weight == ExecutionParams().max_position_weight
    assert p.max_position_weight == 0.20                      # input never mutated
    q1M, _ = apply_capital_tier(p, 1_000_000)                 # top tier == base config
    assert q1M.max_order_notional == p.max_order_notional


def test_execution_risk_profile():
    """Conservative = byte-identical params (base values ARE the profile);
    growth applies the documented posture; tiers keep their economic wins on
    small accounts but never clobber the profile on the unbounded tier."""
    import os, json, tempfile
    import config
    from execution_engine import (ExecutionParams, apply_risk_profile,
                                  apply_capital_tier)
    from portfolio_orchestrator import OrchestratorParams

    # every profile key must exist on its target dataclass (typo guard)
    op = OrchestratorParams(**config.ORCHESTRATOR)
    base = ExecutionParams(**config.EXECUTION)
    for name, spec in config.RISK_PROFILES.items():
        assert all(hasattr(base, k) for k in spec.get("execution", {})), name
        assert all(hasattr(op, k) for k in spec.get("orchestrator", {})), name

    # conservative and unknown names are exact no-ops
    cons, _ = apply_risk_profile(base, "conservative", config.RISK_PROFILES)
    assert cons == base
    unk, _ = apply_risk_profile(base, "yolo", config.RISK_PROFILES)
    assert unk == base
    assert base.take_profit_pct == 0.20          # input never mutated

    # growth applies the moderate posture agreed 2026-07-17
    g, _ = apply_risk_profile(base, "growth", config.RISK_PROFILES)
    assert (g.risk_profile, g.max_position_weight) == ("growth", 0.25)
    assert (g.take_profit_pct, g.stop_loss_pct) == (0.0, 0.10)
    assert (g.trailing_stop_pct, g.trailing_arm_pct) == (0.10, 0.08)
    assert g.derisk_regimes == {"high_vol": 0.7, "unknown": 0.7}
    assert (g.derisk_drawdown_pct, g.max_order_notional) == (0.12, 50_000)

    # unbounded tier must NOT clobber growth back to base ($1M account)…
    t1M, _ = apply_capital_tier(g, 1_000_000)
    assert (t1M.max_position_weight, t1M.max_order_notional) == (0.25, 50_000)
    # …while small-account tiers still win on the sizing keys (economics)
    t5k, _ = apply_capital_tier(g, 5_000)
    assert (t5k.max_position_weight, t5k.max_order_notional) == (0.34, 3_000)
    assert t5k.take_profit_pct == 0.0            # posture keys survive tiers

    # toggle-file round trip — redirected to a temp path, never the real file
    old = config.RISK_PROFILE_PATH
    try:
        fd, tmp = tempfile.mkstemp(suffix=".json"); os.close(fd)
        config.RISK_PROFILE_PATH = tmp
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"profile": "growth"}, f)
        assert config.active_risk_profile() == "growth"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("not json")                  # corrupt → safe fallback
        assert config.active_risk_profile() == "conservative"
        os.remove(tmp)                           # missing → safe fallback
        assert config.active_risk_profile() == "conservative"
    finally:
        config.RISK_PROFILE_PATH = old


def test_execution_instrument_policy():
    """long_only drops shorts and whole pairs; never_trade blacklists tickers."""
    import execution_engine as E
    alloc = pd.DataFrame([
        {"Strategy": "momentum", "Active": "✅", "Allocation_%": 40.0},
        {"Strategy": "pairs_trading", "Active": "✅", "Allocation_%": 30.0},
    ])
    cache = {
        "orch_result": {"allocation_table": alloc},
        "mom_cs": pd.DataFrame([{"ticker": "GLD", "cs_signal": 1},
                                {"ticker": "VXX", "cs_signal": 1},
                                {"ticker": "XLE", "cs_signal": -1}]),
        "leg_snapshots": {"pairs_trading": {
            "asset_y": "QQQ", "asset_x": "SPY", "beta": 0.9, "position": 1.0,
            "price_y": 600.0, "price_x": 660.0}},
    }
    base = dict(max_position_weight=1.0, max_gross_exposure=10.0)
    w0 = E.build_target_weights(cache, E.ExecutionParams(**base))
    assert w0["XLE"] < 0 and "VXX" in w0 and w0["SPY"] < 0   # permissive baseline
    w1 = E.build_target_weights(cache, E.ExecutionParams(
        **base, long_only=True, never_trade=("VXX",)))
    assert all(v > 0 for v in w1.values())                    # no shorts at all
    assert "VXX" not in w1 and "XLE" not in w1                # blacklist + short dropped
    assert "SPY" not in w1 and "QQQ" not in w1                # pair skipped wholesale
    assert abs(w1["GLD"] - 0.40) < 1e-9                       # momentum re-split to longs


def test_execution_risk_scaling():
    """De-risk overlay: regime brake scales gross, drawdown brake goes to cash."""
    from execution_engine import ExecutionParams, apply_risk_scaling
    p = ExecutionParams()                       # high_vol→0.5, dd 10%→0.0
    w = {"AAA": 0.2, "BBB": -0.2}
    out, notes = apply_risk_scaling(w, "mean_reverting", 100_000, 100_000, p)
    assert out == w and not notes                              # calm → no-op
    out, notes = apply_risk_scaling(w, "HIGH_VOL", 100_000, 100_000, p)
    assert abs(out["AAA"] - 0.1) < 1e-12 and abs(out["BBB"] + 0.1) < 1e-12
    assert notes and notes[0]["kind"] == "regime"              # enum-ish case ok
    out, notes = apply_risk_scaling(w, "mean_reverting", 89_000, 100_000, p)
    assert out["AAA"] == 0 and out["BBB"] == 0                 # −11% → cash
    assert any(n["kind"] == "drawdown_brake" for n in notes)
    out, notes = apply_risk_scaling(w, "high_vol", 89_000, 100_000, p)
    assert out["AAA"] == 0                                     # min(0.5, 0) = 0
    out, _ = apply_risk_scaling(w, "high_vol", 89_000, 100_000,
                                ExecutionParams(derisk_enabled=False))
    assert out == w                                            # master switch off


def test_execution_market_hours_guard():
    """--send transmits only Mon-Fri 09:30-15:55 ET (no after-hours queueing)."""
    import datetime as dt
    from execution_engine import _market_hours_ok
    def at(wd, h, m):   # weekday 0=Mon
        base = dt.datetime(2026, 7, 6)          # a Monday
        return base + dt.timedelta(days=wd, hours=h, minutes=m)
    assert _market_hours_ok(at(0, 15, 45)) is True      # Mon 15:45 — the task slot
    assert _market_hours_ok(at(0, 9, 30)) is True       # open
    assert _market_hours_ok(at(0, 9, 29)) is False      # pre-open
    assert _market_hours_ok(at(0, 15, 55)) is False     # too close to the bell
    assert _market_hours_ok(at(0, 18, 30)) is False     # evening
    assert _market_hours_ok(at(5, 12, 0)) is False      # Saturday


def test_execution_guard_paper_vs_live():
    """Paper trading needs 2 opt-ins; real money needs 4."""
    from data_loader import IBConfig
    import execution_engine as E
    def send(paper, dry, orders, money):
        return E.ExecutionEngine(IBConfig(paper_trading=paper),
            E.ExecutionParams(dry_run=dry, allow_orders=orders, allow_live_money=money))._will_send()
    assert send(True, True, False, False) is False     # default = nothing
    assert send(True, False, True, False) is True      # paper armed
    assert send(False, False, True, False) is False    # live blocked w/o money gate
    assert send(False, False, True, True) is True       # live fully armed


def test_execution_targets_and_guards():
    """Target aggregation: single-name + pair legs, caps, churn, fat-finger."""
    import execution_engine as E
    alloc = pd.DataFrame([
        {"Strategy": "momentum", "Active": "✅", "Allocation_%": 40.0},
        {"Strategy": "pairs_trading", "Active": "✅", "Allocation_%": 30.0},
    ])
    cache = {
        "orch_result": {"allocation_table": alloc},
        "mom_cs": pd.DataFrame([{"ticker": "GLD", "cs_signal": 1}]),
        "leg_snapshots": {"pairs_trading": {
            "asset_y": "QQQ", "asset_x": "SPY", "beta": 0.9, "position": 1.0,
            "price_y": 600.0, "price_x": 660.0}},
    }
    w = E.build_target_weights(cache, E.ExecutionParams(max_position_weight=1.0, max_gross_exposure=10.0))
    g = 600 + 0.9 * 660
    assert abs(w["GLD"] - 0.40) < 1e-9
    assert abs(w["QQQ"] - 0.30 * 600 / g) < 1e-9 and abs(w["SPY"] + 0.30 * 0.9 * 660 / g) < 1e-9
    assert abs((abs(w["QQQ"]) + abs(w["SPY"])) - 0.30) < 1e-9          # pair gross == alloc
    wc = E.build_target_weights(cache, E.ExecutionParams(max_position_weight=0.20))
    assert max(abs(v) for v in wc.values()) <= 0.20 + 1e-9             # per-name cap
    p = E.ExecutionParams()
    prices = {"AAPL": 255.0}
    plan = E.compute_orders({"AAPL": 11}, {"AAPL": 10}, prices, 100_000, p)
    assert not plan.orders and plan.skipped                            # churn guard
    p2 = E.ExecutionParams(max_order_notional=5000)
    plan2 = E.compute_orders({"AAPL": 100}, {}, prices, 100_000, p2)
    assert next(o for o in plan2.orders if o.ticker == "AAPL").est_notional <= 5000  # fat-finger


def test_orchestrator_benchmark_gate():
    """2026-08-21 audit: capital requires a benchmark edge, not just Sharpe>0.

    A strategy that merely tracks its universe must NOT be funded however good
    its absolute Sharpe looks; one that genuinely beats it must be. Also locks
    the fail-closed rule (no equity curve => unmeasured => no capital) and the
    escape hatch that restores the old behaviour.
    """
    import config
    from portfolio_orchestrator import PortfolioOrchestrator, OrchestratorParams
    prices = _load()
    idx    = prices.index
    bench  = prices.pct_change(fill_method=None).mean(axis=1).fillna(0.0)

    def curve_from(daily):
        return pd.DataFrame({"equity": 100_000 * (1 + daily).cumprod()}, index=idx)

    # A clone of the benchmark: strong absolute Sharpe, zero edge over it.
    tracker = curve_from(bench)
    # The same book plus a steady 12%/yr — a real, detectable edge.
    winner  = curve_from(bench + 0.12 / 252)
    rep     = {"sharpe_ratio": 1.5, "annual_return_pct": 12.0,
               "max_drawdown_pct": 10.0, "win_rate_pct": 55.0, "total_trades": 40}

    p = OrchestratorParams(**config.ORCHESTRATOR)
    o = PortfolioOrchestrator(prices, p)
    o.register_strategy("tracker",    rep, True, equity_curve=tracker)
    o.register_strategy("winner",     rep, True, equity_curve=winner)
    o.register_strategy("unmeasured", rep, True)          # no curve at all
    _quiet(o.run)

    assert not o.strategies["tracker"].active, \
        f"universe-tracker funded: t={o.strategies['tracker'].excess_tstat}"
    assert o.strategies["winner"].active, \
        f"real edge rejected: t={o.strategies['winner'].excess_tstat}"
    assert not o.strategies["unmeasured"].active          # fails closed
    assert not o.strategies["unmeasured"].measured
    assert o.strategies["winner"].excess_tstat > p.min_excess_tstat
    assert o.strategies["tracker"].excess_tstat <= p.min_excess_tstat
    # Excess is measured against the universe MINUS the never-trade names, so
    # a blacklisted decaying asset cannot lower the bar.
    assert "VXX" in p.benchmark_exclude or "VXX" not in prices.columns

    # Escape hatch: turning the gate off restores pre-audit behaviour.
    import dataclasses
    o2 = PortfolioOrchestrator(prices, dataclasses.replace(p, require_benchmark_edge=False))
    o2.register_strategy("tracker", rep, True, equity_curve=tracker)
    _quiet(o2.run)
    assert o2.strategies["tracker"].active


def test_wfo_validates_the_deployed_path():
    """2026-08-21 audit: the WFO must test what actually trades.

    Momentum deploys run_cross_sectional_portfolio but was being walk-forwarded
    on run(ticker) — a different strategy. Detection keys off the same flag
    main.run_momentum uses, so the two cannot drift apart again. Also locks the
    OOS warmup (without it a 63-day window is pure warmup and scores as cash)
    and that the warmup prefix stays strictly in the past.
    """
    import config
    from walk_forward_optimiser import (WalkForwardOptimiser, WalkForwardParams,
                                        _portfolio_eval, _report_from_curve)
    from momentum_strategy import MomentumStrategy, MomentumParams
    from backtest_engine import BacktestEngine, BacktestParams
    prices = _load()

    # Detection follows the deployed-path flag, both ways.
    mp = MomentumParams(**config.MOMENTUM)
    s  = MomentumStrategy(prices, mp)
    assert mp.use_cross_sectional_eval and _portfolio_eval(s, mp)
    assert not _portfolio_eval(s, MomentumParams(use_cross_sectional_eval=False))

    # EVERY knob in the grid must move the deployed path's score. A knob the
    # cross-sectional book ignores (long_window in "12_1" mode, or the old
    # momentum_threshold/fast_ma pair) turns its axis of the cross-product
    # into duplicate cells and the "optimisation" into a coin flip.
    bt   = BacktestParams(**config.BACKTEST)
    grid = config.WFO_GRIDS["momentum"]
    def sharpe_with(**kw):
        q = MomentumParams(**config.MOMENTUM)
        for k, v in kw.items(): setattr(q, k, v)
        return MomentumStrategy(prices, q).run_cross_sectional_portfolio(bt)["report"]["sharpe_ratio"]
    for key, values in grid.items():
        assert hasattr(MomentumParams(), key), f"grid key {key} is not a param"
        scores = {sharpe_with(**{key: v}) for v in values}
        assert len(scores) > 1, f"grid axis {key!r} is a no-op on the deployed path: {scores}"

    wf = WalkForwardParams(in_sample_days=252, out_sample_days=63,
                           param_grid=dict(grid),
                           **{**config.WALK_FORWARD, "verbose": False})
    assert wf.oos_warmup_days >= MomentumParams().cs_lookback_12_1, \
        "warmup must cover the longest ranking window or OOS is all cash"
    res = _quiet(WalkForwardOptimiser(wf).run,
                 prices=prices, base_params=MomentumParams(),
                 strategy_factory=MomentumStrategy,
                 backtest_factory=functools.partial(BacktestEngine, bt),
                 ticker=prices.columns[0])
    df = res["summary_df"]
    assert not df.empty and (df["OOS_Trades"] > 0).all(), \
        "OOS windows hold nothing — warmup prefix is not reaching the strategy"

    # Warmup is prior data only: scoring starts at the OOS boundary, so a
    # curve trimmed there cannot include pre-boundary bars.
    eq = pd.Series(range(300), index=pd.bdate_range("2020-01-01", periods=300),
                   dtype=float) + 100.0
    cut = eq.index[200]
    trimmed = _report_from_curve(eq.loc[eq.index >= cut], bt)
    assert trimmed["final_capital"] == eq.iloc[-1]
    assert trimmed["total_return_pct"] < _report_from_curve(eq, bt)["total_return_pct"]


def test_momentum_traded_and_scored_paths_agree():
    """The ranking that TRADES and the ranking that is SCORED must be one formula.

    run_cross_sectional() -> cache["mom_cs"] -> execution target weights is what
    the live book acts on; run_cross_sectional_portfolio() is what the
    orchestrator scores and the walk-forward validates. If a ranking knob moves
    one and not the other, the system silently validates one strategy and trades
    another — the 2026-08-21 audit finding. Both must route through
    cs_momentum_score, in every mode.
    """
    import config
    from momentum_strategy import (MomentumStrategy, MomentumParams,
                                   cs_momentum_score)
    prices = _load()

    for mode, skip in [("composite", 0), ("composite", 21), ("12_1", 0), ("12_1", 21)]:
        p = MomentumParams(**config.MOMENTUM)
        p.cs_score_mode, p.skip_recent_days = mode, skip
        s = MomentumStrategy(prices, p)

        # Universe-wide score (what the portfolio backtest ranks on)...
        wide, warm = cs_momentum_score(prices, p)
        assert warm > 0
        # ...must equal the per-asset score the live ranking path publishes.
        for tk in prices.columns:
            per_asset = s.indicator_engine.compute_all(prices[tk])["momentum_score"]
            a, b = wide[tk].fillna(0), per_asset.fillna(0)
            assert np.allclose(a.values, b.values, atol=1e-12), \
                f"{mode}/skip={skip}: {tk} scored differently by the two paths"

        # And the published live ranking must be the top cs_top_pct of it.
        cs = s.run_cross_sectional()
        live = set(cs[cs["cs_signal"] == 1]["ticker"])
        n    = max(1, int(len(cs) * p.cs_top_pct))
        want = set(wide.iloc[-1].dropna().sort_values(ascending=False).head(n).index)
        assert live == want, f"{mode}/skip={skip}: live picks {live} != score top-{n} {want}"

    # A ranking knob must actually move the live ranking, or it is decorative.
    # Compare the full published ORDER, not just the top slot: this fixture is
    # 6 tickers, so cs_top_pct selects one name and both modes can agree on it
    # while ranking everything below it differently.
    def order(mode):
        q = MomentumParams(**config.MOMENTUM); q.cs_score_mode = mode
        c = MomentumStrategy(prices, q).run_cross_sectional()
        return tuple(c.sort_values("momentum_score", ascending=False)["ticker"])
    assert order("composite") != order("12_1"), \
        "cs_score_mode does not change the live ranking at all"


def test_wfo_efficiency_ignores_degenerate_windows():
    """A near-zero in-sample score makes OOS/IS explode and carry no signal
    (observed IS 0.003 -> 'efficiency' 837, which dominated the average).
    Those windows report NaN, fail the gate, and are skipped by the mean."""
    import numpy as _np
    from walk_forward_optimiser import WalkForwardParams, WalkForwardOptimiser
    p = WalkForwardParams(min_is_score=0.10, min_efficiency=0.40)
    assert p.min_is_score > 0
    eff = lambda is_s, oos: (oos / is_s) if is_s >= p.min_is_score else float("nan")
    assert _np.isnan(eff(0.003, 2.512))                 # undefined, not 837
    assert not (eff(0.003, 2.512) >= p.min_efficiency)  # NaN never passes
    assert abs(eff(1.0, 0.8) - 0.8) < 1e-12             # normal case unchanged
    assert _np.nanmean([eff(0.003, 2.512), eff(1.0, 0.8)]) == 0.8
    assert WalkForwardOptimiser(p)._empty_result()["avg_efficiency"] == 0.0


# ── runner (no pytest needed) ──────────────────────────────────────────────
def _run():
    import sys
    for s in ("stdout", "stderr"):
        try: getattr(sys, s).reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for t in tests:
        try:
            t(); passed += 1; print(f"  [PASS] {t.__name__}")
        except Exception as e:
            failed += 1
            import traceback
            print(f"  [FAIL] {t.__name__}: {e}")
            print("    " + traceback.format_exc().splitlines()[-1])
    print(f"\n  {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run())
