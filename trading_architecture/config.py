"""
config.py
=========
Single source of truth for all strategy, engine, and overlay parameters.

This is the one place to edit when tuning. Each dict below is unpacked into the
matching dataclass at runtime, e.g. ``MeanReversionParams(**config.MEAN_REVERSION)``.
Previously these values were hardcoded inside each ``run_*`` function in main.py,
duplicating the dataclass defaults — two sources of truth that could silently
drift apart. Centralising them here means a tuning change is made (and reviewed)
in exactly one location.

Layering note
-------------
These are the BASE parameters. At runtime the AdaptiveParamEngine applies
regime-dependent overrides on top of them (see main.apply_overrides). So the
effective parameters in any given run = base (here) + adaptive overrides.

IMPORTANT — which base values are actually live vs. overridden
-------------------------------------------------------------
For the detected regime, AdaptiveParamEngine (portfolio_orchestrator.py)
OVERWRITES the following base values — so editing them here has NO effect in a
regime that overrides them (the override wins). Tune these in the regime table
in AdaptiveParamEngine.REGIME_PARAMS, not here:

  MEAN_REVERSION / EXPANDED_MR / CALENDAR_SPREAD (all use the "mean_reversion"
      override block): entry_z, stop_z, exit_z, lookback_window,
      trend_slope_threshold, use_regime_filter
  PAIRS_TRADING : entry_z, stop_z, exit_z, min_rolling_corr
  MOMENTUM      : momentum_threshold, rsi_upper, rsi_lower, fast_ma, slow_ma
  VOLATILITY    : entry_vol_pct, mode
  STAT_ARB      : entry_z, stop_z, exit_z
  BACKTEST      : capital_per_trade, vol_target_pct (via the "_backtest" block)

Everything else here (windows, thresholds, weights, costs, gates, etc.) is NOT
touched by the adaptive layer, so this file is the place to tune those.
(Note: overrides apply only where the target dataclass has the attribute — e.g.
the per-strategy "capital_per_trade" overrides are no-ops because strategy
params have no such field; only the "_backtest" block changes capital sizing.)

Excluded by design
------------------
* IBConfig / DataLoader settings (ports, paths, dates) live in main() — these
  are deployment/environment config, not tuning knobs.
* MacroOverlay ticker lists are derived from the live universe at runtime, so
  they cannot be static config.
* WalkForward in_sample_days / out_sample_days are computed from the data length
  in run_walk_forward; everything else for the WFO is here.
"""

import os

# ── Broker connection (Interactive Brokers) ───────────────────────────────
# Single place to set the broker connection. Ports are derived automatically:
#   use_gateway=True  → IB Gateway:  paper 4002 / live 4001
#   use_gateway=False → TWS:         paper 7497 / live 7496
# Flipping paper_trading=False (with the execution allow_live_money gate) is the
# only change needed to go live.
IB = dict(
    paper_trading = True,        # True = paper account, False = live
    host          = "127.0.0.1",
    client_id     = 1,
    use_gateway   = True,        # running IB Gateway (not TWS)
)

# ── Price data source ──────────────────────────────────────────────────────
# mode:
#   "live"     — Interactive Brokers historical bars (ADJUSTED_LAST = split +
#                dividend adjusted). Needs Gateway running + market-data
#                permissions for the universe. First run fetches & caches to
#                csv_dir; later runs read the cache (no Gateway needed).
#   "auto"     — local CSV cache first, then yfinance fallback (no broker).
#   "csv"      — local CSV files only (fully offline).
#   "yfinance" — force a fresh Yahoo download.
# With Gateway you do NOT need yfinance — "live" is the recommended source.
DATA = dict(
    mode       = "live",
    start_date = "2018-01-01",
    csv_dir    = "data",
)


# ── Execution layer (paper→live progression) ──────────────────────────────
# Loaded ONLY by `python execution_engine.py --send` (the scheduled paper-
# execution task). Bare `python execution_engine.py` stays a hard-coded
# dry-run regardless of these flags — safe by default, forever.
#
# Current state (armed 2026-07-03): PAPER trading. Orders go to the paper
# account (config.IB paper_trading=True → port 4002). Real money requires
# BOTH paper_trading=False (above) AND allow_live_money=True (below) — and
# the test suite intentionally fails if that combo is set, forcing a
# conscious edit when the time comes.
EXECUTION = dict(
    dry_run          = False,   # armed: build AND transmit the plan
    allow_orders     = True,    # armed: transmission enabled
    allow_live_money = False,   # NOT live money — paper only
    order_type       = "MKT",
    max_gross_exposure  = 1.00,   # no leverage
    max_position_weight = 0.20,   # per-name cap (fraction of NAV)
    rebalance_threshold = 0.005,  # skip deltas < 0.5% NAV (churn guard)
    min_order_notional  = 100.0,
    max_order_notional  = 25_000, # fat-finger clip per order per run
    # Sell conditions (risk exits) — checked on LIVE positions vs broker avg
    # cost every run; a breach forces the position closed regardless of the
    # day's strategy signals. Directional, so shorts are protected too.
    risk_exits_enabled  = True,
    stop_loss_pct       = 0.08,   # close at −8% from avg cost
    take_profit_pct     = 0.20,   # close at +20% (set 0 to disable)
    trailing_stop_pct   = 0.06,   # exit on 6% give-back from the position's peak…
    trailing_arm_pct    = 0.05,   # …once it has been up ≥5% (locks in gains;
                                  #    e.g. peaked +15% → exits near +8%)
    # Human approval gate (2026-07-06, Mark's call): every STRATEGY order
    # (entries, increases, signal exits, trims) transmits only if ticked in
    # the dashboard (Live Broker → Trade Approvals) — tick nothing = trade
    # nothing that day. PROTECTIVE orders (stop-loss / take-profit /
    # trailing exits, drawdown brake, --flatten) run AUTOMATICALLY even if
    # nobody logs in; they appear in the table pre-ticked and labelled, and
    # unticking one vetoes that specific action for the next run.
    # Decisions are single-use, 36h expiry.
    require_approval    = True,
    approval_scope      = "all",
    # Portfolio de-risking — carry cash when conditions are hostile. The
    # regime brake scales gross exposure by the pipeline's detected regime;
    # the drawdown brake goes to cash at −10% NAV from the tracked peak and
    # LATCHES by creating HALT_TRADING (delete the file to resume). Cash is
    # productive: it earns interest at IB (and the risk-free rate in
    # backtests), so "nothing is safe" = hold cash, deliberately.
    derisk_enabled        = True,
    derisk_regimes        = {"high_vol": 0.5, "unknown": 0.5},
    derisk_drawdown_pct   = 0.10,
    derisk_drawdown_scale = 0.0,
    # Instrument policy (2026-07-06, Mark's call): LONG-ONLY — no short
    # selling in the live book (research still simulates both sides; closing
    # an existing short is always allowed). VXX blacklisted: volatility ETNs
    # are derivatives in a wrapper and the classic portfolio-destroyer.
    # Note: the system holds no options/futures capability at all — Stock
    # contracts only — so "no derivatives" is structural; this makes it policy.
    long_only   = True,
    never_trade = ["VXX"],
    # Capital tiers — allocation adapts to LIVE account size automatically
    # (first ceiling above NAV wins; None = no ceiling). Small accounts run
    # fewer/larger positions and rebalance less (IB's ~$1 min commission and
    # whole-share rounding punish many small orders); large accounts
    # diversify and rebalance finely. The unbounded tier equals the base
    # values above, so today's $1M paper behaviour is unchanged.
    capital_tiers_enabled = True,
    capital_tiers = [
        [10_000,  dict(max_position_weight=0.34, rebalance_threshold=0.020,
                       min_order_notional=200.0, max_order_notional=3_000)],
        [25_000,  dict(max_position_weight=0.25, rebalance_threshold=0.015,
                       min_order_notional=250.0, max_order_notional=6_000)],
        [100_000, dict(max_position_weight=0.20, rebalance_threshold=0.010,
                       min_order_notional=300.0, max_order_notional=15_000)],
        # Unbounded tier: NO overrides — base values (or the active risk
        # profile's, see RISK_PROFILES below) apply untouched. It used to
        # restate the base values, which would have silently clobbered a
        # profile's sizing keys back to conservative on the $1M account.
        [None,    dict()],
    ],
)

# ── Risk profiles (2026-07-17, Mark's call): one toggle, two postures ──────
# The dashboard sidebar toggle (🛡 Conservative / 🚀 Growth) writes
# RISK_PROFILE_PATH; the nightly pipeline (orchestrator overrides) and the
# 15:45 execution run (execution overrides) both read it back through
# active_risk_profile(). Switching is ALWAYS manual — the dashboard's
# Profile Advisor only recommends (advise-only, Mark's call).
#
# "conservative" applies NO overrides: the base values above ARE the
# conservative profile, so behaviour is bit-identical to the pre-profile
# system (guarded by test_execution_risk_profile).
#
# "growth" trades the SAME validated signals with a growth posture — more
# concentration and longer holds, not new bets. Still long-only, still no
# leverage, approval gate / kill switch / market-hours guard unchanged.
# Expect ~1.3-1.5× the return amplitude in BOTH directions.
#
# Interaction with capital tiers: the profile is applied BEFORE the tier,
# so on sub-$100K accounts the tier's sizing keys (per-name cap, churn,
# order clips) deliberately win — those are commission/rounding economics.
# The posture keys (take-profit off, trailing, stop, de-risk scales, brake)
# have no tier overlap and apply at every account size.
RISK_PROFILE_DEFAULT = "conservative"
RISK_PROFILE_PATH    = os.path.join(".nightly", "risk_profile.json")

RISK_PROFILES = {
    "conservative": dict(execution={}, orchestrator={}),
    "growth": dict(
        execution=dict(
            max_position_weight = 0.25,    # 20% → 25% per name
            stop_loss_pct       = 0.10,    # −8% → −10%: fewer whipsaw exits
            take_profit_pct     = 0.0,     # OFF — let winners run; the
                                           #   trailing stop becomes the exit
            trailing_stop_pct   = 0.10,    # 6% → 10% give-back from peak…
            trailing_arm_pct    = 0.08,    # …once up ≥8% (was ≥5%)
            derisk_regimes      = {"high_vol": 0.7, "unknown": 0.7},  # was ×0.5
            derisk_drawdown_pct = 0.12,    # brake at −12% NAV (still latches)
            max_order_notional  = 50_000,  # bigger rebalances land in one day
        ),
        orchestrator=dict(
            max_allocation_per_strategy = 0.55,   # 0.40 → 0.55: momentum (the
            # validated 12-name cross-sectional engine) may carry more of the book
        ),
    ),
}


def active_risk_profile() -> str:
    """Active profile name from the dashboard's toggle file, falling back to
    RISK_PROFILE_DEFAULT when the file is missing, unreadable, or names an
    unknown profile — a trading run must never crash on a bad toggle file."""
    try:
        import json
        with open(RISK_PROFILE_PATH, encoding="utf-8") as f:
            name = str(json.load(f).get("profile", "")).lower()
        return name if name in RISK_PROFILES else RISK_PROFILE_DEFAULT
    except Exception:
        return RISK_PROFILE_DEFAULT

# ── Wave A: Universe screener ──────────────────────────────────────────────
SCREENER = dict(
    coint_pvalue_threshold=0.05, coint_pvalue_loose=0.10,
    min_half_life=5.0, max_half_life=40.0,
    hurst_mr_threshold=0.45, hurst_consistency_pct=0.60,
    cluster_corr_threshold=0.70, top_n_pairs=20, verbose=False,
    # Scaling knobs (kick in only as the universe grows; no effect at ~6-20
    # tickers). See UniverseScreenerParams for details.
    cluster_threshold_dynamic=True,   # tighten cluster cut with log(n) above 20
    coint_corr_prefilter=0.30,        # skip near-uncorrelated pairs before coint
    prefilter_min_pairs=100,          # pre-filter only above this many pairs
    screen_n_jobs=-1,                 # ProcessPool cores for the coint scan
    screen_max_workers=8,
    screen_parallel_min=64,           # parallelise only above this many pairs
    use_johansen_confirm=True,        # Johansen confirms E-G passers (cuts false +ves)
    johansen_sig_level=1,             # 0=90%, 1=95%, 2=99%
)

# ── Wave B: Strategies ─────────────────────────────────────────────────────
MEAN_REVERSION = dict(
    lookback_window=60, entry_z=2.0, exit_z=0.0, stop_z=3.5,
    max_half_life=20.0, min_half_life=2.0, adf_pvalue_threshold=0.05,
    hurst_threshold=0.45, use_regime_filter=True,
    trend_ma_window=50, trend_slope_threshold=0.001,
    use_rolling_zscore=True, vol_window=20,
)

MOMENTUM = dict(
    short_window=20, medium_window=60, long_window=120,
    fast_ma=20, slow_ma=50, rsi_window=14, rsi_upper=70.0, rsi_lower=30.0,
    macd_fast=12, macd_slow=26, macd_signal=9, atr_window=14, roc_window=20,
    cs_top_pct=0.33, cs_bot_pct=0.33, require_ma_cross=True,
    require_macd=True, use_rsi_filter=True, use_atr_sizing=True,
    momentum_threshold=0.02,
    # Evaluate momentum as its cross-sectional portfolio (fixes the noise
    # Sharpe that disabled it; see MomentumParams). Set False to revert to the
    # old single-asset evaluation.
    use_cross_sectional_eval=True,
    # 12-1 momentum: skip the most recent month when ranking (see
    # MomentumParams.skip_recent_days). 0 = current behaviour; the walk-forward
    # grid tries both so the out-of-sample result decides, not a full-sample
    # table. Deliberately NOT flipped on the strength of this 8.6-year sample —
    # the difference is not statistically separable in it.
    skip_recent_days=0,
)

PAIRS_TRADING = dict(
    max_pvalue=0.05, min_half_life=2.0, max_half_life=25.0,
    max_hurst=0.45, min_correlation=0.70, hedge_ratio_window=60,
    use_rolling_hedge=True, zscore_window=30, entry_z=2.0,
    exit_z=0.5, stop_z=3.5, use_kalman=False, kalman_delta=1e-4,
    kalman_vt=1e-3, correlation_window=60, min_rolling_corr=0.60,
    max_pairs_active=5,
)

VOLATILITY = dict(
    rv_short_window=10, rv_medium_window=21, rv_long_window=63,
    annualise_factor=252, vr_spike_threshold=1.20, vr_crush_threshold=0.80,
    vov_window=21, vov_threshold=0.30, bb_window=20, bb_std=2.0,
    ewma_lambda=0.94, atr_window=14, atr_expansion_mult=1.50,
    skew_window=60, kurt_window=60, high_kurt_threshold=3.0,
    entry_vol_pct=0.20, low_vol_pct=0.10, vol_trend_window=10, mode="adaptive",
)

STAT_ARB = dict(
    n_factors=3, pca_lookback=120, min_variance_explained=0.70,
    residual_zscore_window=30, entry_z=2.0, exit_z=0.5, stop_z=3.5,
    adf_pvalue_threshold=0.05, min_half_life=2.0, max_half_life=20.0,
    min_assets=3, max_assets=6, basket_lookback=60,
    enforce_dollar_neutral=True, min_kappa=0.05,
    max_gross_exposure=2.0, max_positions=5,
)

EXPANDED_MR = dict(
    lookback_window=60, entry_z=2.0, exit_z=0.0, stop_z=3.5,
    rsi_window=14, rsi_oversold=30.0, rsi_overbought=70.0,
    rsi_confirm_window=3, bb_window=20, bb_std=2.0,
    bb_exit_std=0.5, bb_confirm_candles=2,
    use_ou=True, use_rsi=True, use_bollinger=True,
    combination_mode="any", ou_weight=0.50, rsi_weight=0.25, bb_weight=0.25,
)

CALENDAR_SPREAD = dict(
    short_window=20, long_window=63,
    entry_z=2.0, exit_z=0.0, stop_z=3.5, verbose=False,
)

# 2026-07-19 carry fix (the SLV incident): rank by TRUE income carry only.
# prior_weight=1.0 turns OFF the price-based "carry residual" (it was
# 12-month momentum in disguise for zero-yield assets and bought SLV
# through a −50% crash); restrict_to_priors makes tickers absent from
# CarryParams.carry_priors (SHY/UUP/VXX) ineligible instead of silently
# defaulting to +1%; momentum_clamp stops the crowding discount from
# REWARDING crashes. The curated priors table lives in carry_strategy.py.
CARRY = dict(
    verbose=False,
    prior_weight=1.0,
    restrict_to_priors=True,
    momentum_clamp=True,
)

# ── Wave B: Regime model + overlays ────────────────────────────────────────
MARKOV = dict(
    n_simulations=5000, horizon_days=63,
    blend_allocations=True, verbose=False,
)

TAIL_RISK = dict(
    base_hedge_fraction=0.02, max_hedge_fraction=0.08,
    beta_target=0.0, beta_tolerance=0.10, verbose=False,
)

# ── Engine: backtest economics ─────────────────────────────────────────────
BACKTEST = dict(
    initial_capital=100_000, capital_per_trade=0.10,
    transaction_cost_pct=0.001, slippage_pct=0.0005,
    max_drawdown_limit=0.20, risk_free_rate=0.05,
    # T-bill sweep (2026-07-03): idle cash earns risk_free_rate daily, so
    # Sharpe (still benchmarked at risk_free_rate) measures value added OVER
    # cash. Before this, ~90% idle capital earned 0 while the benchmark
    # charged 5%/yr, making the WFO gate "Sharpe >= 0" unreachable for every
    # strategy regardless of trade quality (0 validated windows). Flipping
    # this changed all equity curves — test_suite hashes re-baselined same day.
    cash_interest=True,
    use_vol_targeting=True, vol_target_pct=0.010, vol_sizing_window=20,
    # Multi-pair scan parallelism (mean-reversion run_all over C(n,2) pairs).
    # Scale-gated like the screener knobs: no effect below mpb_parallel_min
    # pairs, so small universes stay serial and bit-identical.
    mpb_n_jobs=-1, mpb_max_workers=8, mpb_parallel_min=64,
)

# ── Wave D: Portfolio orchestrator + regime detection ──────────────────────
ORCHESTRATOR = dict(
    total_capital=100_000, allocation_method="sharpe",
    regime_lookback=60, vol_high_threshold=0.25, vol_low_threshold=0.08,
    trend_adx_threshold=25.0, hurst_mr_threshold=0.45,
    max_allocation_per_strategy=0.40, min_allocation_per_strategy=0.05,
    min_sharpe_to_allocate=0.0, max_drawdown_to_allocate=0.40,
    # 2026-08-21 validity audit: the Sharpe gate above is necessary but
    # nowhere near sufficient — the T-bill sweep alone clears it, and a
    # 0.91-beta long book inherits the market's Sharpe for free. Momentum
    # scored Sharpe 0.564 (pass) while LOSING to equal-weighting its own
    # universe on return (14.78% vs 15.51%), Sharpe (0.564 vs 0.657) AND
    # drawdown (34.3% vs 30.7%), with alpha t = 0.28. Capital now requires a
    # positive Newey-West t on excess return over that universe.
    # Setting require_benchmark_edge=False restores the old behaviour.
    require_benchmark_edge=True,
    min_excess_tstat=2.0,
    # VXX is blacklisted for trading, so it must not sit in the benchmark
    # basket — its structural decay would lower the bar the strategies have
    # to clear. Mirrors EXECUTION["never_trade"].
    benchmark_exclude=tuple(EXECUTION["never_trade"]),
    # 2026-07-19 audit fixes:
    # perm_confirm_only — permutation entropy may only confirm a base regime
    # signal, never decide alone (it was the SOLE MEAN_REVERTING vote; at
    # order 3/60 samples it fires near-always → regime was effectively
    # hardcoded). No base signal → honest UNKNOWN.
    perm_confirm_only=True,
    # unallocatable_strategies — no execution path exists for these, so they
    # must not absorb allocation (the 5% floor + water-filling was parking
    # 45% of the book on Sharpe-0.000 strategies). mean_reversion/stat_arb
    # have no execution wiring at all; pairs_trading only executes its legs
    # when shorts are allowed, so it is unallocatable while long_only=True.
    unallocatable_strategies=(
        ("mean_reversion", "stat_arb", "pairs_trading")
        if EXECUTION["long_only"] else ("mean_reversion", "stat_arb")
    ),
    # ↑ 0.30→0.40 (2026-07-08): 0.30 was tuned for market-neutral strategies
    # (pairs/MR/stat_arb, <10% DD) and excluded long-only equity strategies
    # whose drawdowns match the market itself (momentum 34% ≈ SPY 34%, QQQ 35%).
    # The portfolio-level −10% NAV drawdown brake is the real protection, so a
    # strict strategy-level DD gate is redundant. 40% still blocks broken ones.
)

# ── Wave C: Validation ─────────────────────────────────────────────────────
# Shared walk-forward settings (in_sample_days / out_sample_days are computed
# from data length in run_walk_forward; param_grid is per-strategy, see below).
WALK_FORWARD = dict(
    step_days=63,
    min_trades=3, min_sharpe=0.0, min_win_rate=0.25,
    min_efficiency=0.40, optimise_metric="sharpe",
    # 2026-08-21: prior bars prepended to BOTH the IS and OOS slices so
    # indicators are warm before scoring starts (each window is still scored
    # only from its own start date — no look-ahead). Must exceed the longest
    # lookback any gridded strategy uses: the momentum book's "12_1" mode
    # ranks on a 252-day window, so 300 covers it and still leaves room for a
    # rebalance to land before the window opens. At 0 a 63-day OOS slice is
    # pure warmup and every strategy scores as 100% cash.
    oos_warmup_days=300,
    verbose=False,
)

# Per-strategy parameter search grids for the walk-forward optimiser. Each grid
# must use parameter names that exist on that strategy's params dataclass.
# Keeping grids small (≈9 combos) keeps WFO fast; widen once tuning on the full
# universe. Add a strategy here to bring it under walk-forward validation.
WFO_GRIDS = {
    "expanded_mr": {
        "entry_z":         [1.8, 2.0, 2.5],
        "lookback_window": [40, 60, 80],
    },
    # 2026-08-21: momentum is walk-forwarded on its DEPLOYED path
    # (run_cross_sectional_portfolio), so the grid must move knobs that path
    # actually reads. The old grid — momentum_threshold / fast_ma — belongs
    # to the single-asset signal generator and has literally no effect on the
    # cross-sectional book, so all nine combos scored identically and the
    # "optimisation" was a no-op. These are the ranking and breadth knobs.
    # cs_top_pct is deliberately NOT gridded. Concentrating the book (top-5
    # instead of top-third) posts a spectacular full-sample number — +9.1%/yr
    # over the universe — but the 2026-08-21 research pass showed why: the
    # hand-picked single names are 43% of the universe and take 78% of a
    # top-5 book's slots. Run on the ETF sleeve alone, top-5 scores Sharpe
    # 0.491 against 0.493 for simply holding those ETFs. Concentration
    # amplifies the universe's selection bias; it does not add edge, and
    # letting an optimiser chase it would bake that bias into the book.
    # long_window is NOT gridded either: in "12_1" mode the ranking uses
    # cs_lookback_12_1 and ignores it, so half of any cross-product with it
    # would be duplicate cells — the same no-op that made the old grid
    # meaningless. Every knob here moves the score in BOTH modes.
    "momentum": {
        "cs_score_mode":    ["composite", "12_1"],
        "skip_recent_days": [0, 21],
    },
}

MONTE_CARLO = dict(
    n_simulations=2000, method="block", block_length=15,
    horizon_days=252, run_stress=True,
    stress_vol_multiplier=2.0, stress_drawdown_shock=-0.15, verbose=False,
)

ML_FILTER = dict(
    confidence_threshold=0.55, min_training_samples=50, verbose=False,
)
