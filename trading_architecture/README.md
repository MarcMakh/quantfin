# Quantitative Trading System

> **Research project, not financial advice.** It is built for an Interactive Brokers **paper** account. Test results and
> past performance don't predict real results. You are responsible for anything you run with it.

Multi-strategy research → backtest → walk-forward validation → portfolio
allocation → execution pipeline, with a desktop/web dashboard and an
Interactive Brokers (Gateway) execution layer.

## Run it

```bash
py -3.13 -m pip install -r requirements.txt   # one-time

py -3.13 main.py            # full pipeline → pipeline_cache.pkl
py -3.13 run_app.py         # dashboard in a native window (FAST — uses the cache)
py -3.13 run_app.py --refresh    # rebuild the pipeline first, then open
streamlit run dashboard.py  # dashboard in the browser (classic)

Health_Check.bat            # full read-only status readout (health_check.py + pause)
Night_Run.bat               # manual nightly trigger (checks/offers Gateway, then collects)
py -3.13 tune.py            # walk-forward parameter tuning (per strategy)
py -3.13 refresh_data.py    # cache adjusted prices from yfinance (fallback source)
py -3.13 execution_engine.py   # DRY-RUN order plan from the latest cache
py -3.13 test_suite.py      # regression tests (run before/after changes)
```

Data source and broker are set in **`config.py`** (`DATA`, `IB`). Default data
source is IB Gateway (`ADJUSTED_LAST`); broker is Gateway paper (port 4002).

**Operating guide: see [RUNBOOK.md](RUNBOOK.md)** — weekly launch procedure,
daily checks, kill switch, troubleshooting, and the go-live checklist.

## Paper-trading connection (validated 2026-07-03)
IB uses **no API key** — the credential is a logged-in IB Gateway process; the
code connects to it on localhost:4002. Validated end-to-end against paper
account: API handshake, account summary, order place + cancel
(far-from-market limit), historical `ADJUSTED_LAST` bars, and the dashboard's
Live Broker snapshot. Gateway needs: API socket clients enabled, port 4002,
"Read-Only API" unchecked, 127.0.0.1 trusted. To re-pull IB data over the CSV
cache: `py -3.13 refresh_data_ib.py` (atomic swap; no-op if Gateway is down).

**Nightly automation:** Windows scheduled task "QuantFin Nightly Agent"
(weekdays 18:30) runs `run_nightly.bat` → `nightly_agent.py --run-if-enabled`.
Toggle with `py -3.13 nightly_agent.py --enable/--disable/--status`. Without an
Anthropic key the run still refreshes data + rebuilds the cache and only skips
the Claude summary. The agent never touches `execution_engine`.

## Safety (execution)
Paper trading needs 2 opt-ins (`dry_run=False`, `allow_orders=True`); trading
real money needs 4 (also `paper_trading=False`, `allow_live_money=True`). Defaults
place nothing. A `HALT_TRADING` file acts as a kill switch.

**PAPER TRADING IS ARMED (2026-07-03)** via `config.EXECUTION`, but only through
the explicit entry point: `py -3.13 execution_engine.py --send` — bare
`execution_engine.py` remains a hard-coded dry-run regardless of config.
Scheduled task "QuantFin Paper Execution" runs `--send` weekdays at **15:45**
(via `run_execution.bat`), trading the previous evening's pipeline signals.

Rails on every run (all knobs in `config.EXECUTION`):
- **Tick-to-trade approval gate** — strategy orders transmit only if ticked
  in the app (🗳 Trade Approvals); 🛡 protective orders (stop-loss −8% /
  take-profit +20% / trailing-stop exits, de-risk reductions, drawdown
  brake, --flatten) run automatically and are individually veto-able.
- **Long-only instrument policy** — no shorts, no derivatives capability at
  all, VXX blacklisted; closing positions is always allowed.
- **Capital tiers** — per-name caps, churn floors and order clips adapt to
  live NAV (small accounts concentrate, large accounts diversify).
- **Portfolio brakes** — high-vol regime halves gross; NAV −10% from peak →
  cash + latched kill switch. Engine state is account-scoped (paper history
  can never trip live brakes).
- Kill-switch file, market-hours guard (09:30–15:55 ET), churn guard,
  fat-finger clip. Gateway down → "cannot place orders", never a partial
  send. Records: `execution_log.jsonl`, `reports\trades_journal.jsonl`,
  `reports\account_history.jsonl`.

**Going live later** is deliberately a three-file edit: `config.IB`
(`paper_trading=False`), `config.EXECUTION` (`allow_live_money=True`), and
`test_suite.py` (`test_execution_config_never_live_armed` fails on the live
combo until you consciously update it).

## File map

**Entry points / tools**
- `main.py` — full pipeline (Waves A–D), writes `pipeline_cache.pkl`
- `run_app.py` — desktop-app launcher (native window) · `launch_app.bat`
- `dashboard.py` — Streamlit dashboard (8 tabs; landing tab 💼 Portfolio =
  live account health/P&L, plus 📡 Live Broker, backtest & research tabs)
- `tune.py` — focused walk-forward tuning runner
- `refresh_data.py` — yfinance adjusted-price cache refresh
- `test_suite.py` — regression tests

**Config**
- `config.py` — single source of truth (params, grids, IB, DATA)

**Data & broker**
- `data_loader.py` — CSV / yfinance / IB historical loader (+ universe)
- `live_broker.py` — read-only live account/position snapshot (IB)
- `execution_engine.py` — target portfolio → IB orders (paper/live, guarded)

**Engines**
- `backtest_engine.py` · `walk_forward_optimiser.py` · `monte_carlo_engine.py`
- `portfolio_orchestrator.py` · `portfolio_correlation_monitor.py`

**Strategies**
- `mean_reversion_strategy.py` · `expanded_mean_reversion.py`
- `momentum_strategy.py` · `pairs_trading_strategy.py` · `stat_arb_strategy.py`
- `volatility_strategy.py` · `calendar_spread_strategy.py` · `carry_strategy.py`

**Screening / statistics / models**
- `universe_screener.py` · `cointegration.py` · `stat_cache.py` · `stats_module.py`
- `markov_regime_model.py` · `ml_signal_filter.py`

**Overlays**
- `macro_overlay.py` · `tail_risk_hedge.py`

**Display**
- `console_display.py` — Rich terminal output

## Allocation gate: strategies must beat the benchmark, not just cash
A strategy earns capital only if it beats **equal-weighting the tradable
universe** — not merely T-bills. `config.ORCHESTRATOR` sets
`require_benchmark_edge=True` and `min_excess_tstat=2.0`; the orchestrator
measures annualised excess return over that benchmark and its **Newey-West**
t-statistic (HAC — daily excess returns from a monthly-rebalanced book are
autocorrelated, and an OLS error would overstate significance). The benchmark
basket drops `EXECUTION["never_trade"]` names so VXX's decay can't lower the
bar. Both numbers appear in the allocation table (`Excess_vs_Univ_%`,
`Excess_t`) and in the rejection reason.

**Fails closed:** a strategy registered without an equity curve is *unmeasured*
and gets nothing. Set `require_benchmark_edge=False` to restore the old
Sharpe-only behaviour.

Why (2026-08-21 audit): `min_sharpe_to_allocate=0.0` is a test almost any
long-only equity book passes — the T-bill sweep alone clears it. Momentum
scored Sharpe 0.564 and was funded 40% while simultaneously **losing** to
equal-weighting its own universe on return (14.78% vs 15.51%), Sharpe (0.564 vs
0.657) *and* drawdown (34.3% vs 30.7%), with an alpha t-stat of 0.28. Under the
new gate it allocates 0% — which is the correct answer until it shows an edge.

## Walk-forward validates the deployed path
The WFO used to call `strategy.run(prices.columns[0])` — single-asset momentum
on QQQ — while the live book trades `run_cross_sectional_portfolio`. Two
different strategies; the deployed one had no out-of-sample result at all.
`walk_forward_optimiser._portfolio_eval` now detects the portfolio path using
**the same condition `main.run_momentum` uses to choose it**, so the validator
follows whatever the pipeline deploys and they cannot drift apart again.

Two supporting fixes: `WALK_FORWARD["oos_warmup_days"]` (200) prepends prior
bars to **both** the in-sample and out-of-sample slices so indicators are warm
before scoring starts — each window is still scored only from its own start
date, so there is no look-ahead. Without it a 63-day OOS window is shorter than
a 120-day ranking window and every strategy evaluates as 100% cash; warming
only the OOS side would leave the IS Sharpe deflated by its own cold start and
inflate every efficiency ratio. And efficiency (OOS/IS) is reported as NaN when the
in-sample score is below `min_is_score` (0.10), since dividing by ~0 produced
values like 837 that dominated the average.

`WFO_GRIDS["momentum"]` now grids `long_window`/`cs_top_pct` — the knobs the
cross-sectional path actually reads. The old `momentum_threshold`/`fast_ma`
grid belonged to the single-asset generator and scored all nine combos
identically.

## Backtest economics
Idle cash earns the risk-free rate daily (`cash_interest=True` in
`config.BACKTEST`, added 2026-07-03). Sharpe is benchmarked against the same
rate, so it measures **value added over holding T-bills** — a strategy that
never trades scores ~0, not −5%/yr. Before this fix, low-deployment strategies
could never reach Sharpe ≥ 0 (the walk-forward gates rejected everything);
flipping it deliberately changed all equity curves, and the test-suite
determinism hashes were re-baselined the same day.

## Performance architecture
All heavy paths are optimised with **bit-identical** guarantees (locked in by
`test_suite.py` equity-curve hashes):
- `stat_cache.py` — content-keyed memos for `coint`, `adfuller`, and the
  per-module Hurst estimators. Repeated tests on identical bytes (winning-pair
  re-runs, walk-forward grid repeats) become dict lookups.
- `backtest_engine.MultiPairBacktester` — the C(n,2) pair scan runs on a
  ProcessPool above 64 pairs (`mpb_*` knobs in `config.BACKTEST`); small
  universes stay serial. Mirrors the screener's scale-gated pool.
- Screener: correlation pre-filter + ProcessPool coint scan (`config.SCREENER`).
- Walk-forward: ProcessPool windows; the winning in-sample report is reused
  instead of recomputed.
- Monte Carlo & pairs kernels: numba-jitted; Markov simulation vectorised.

## Notes
- Use `py -3.13` (has the dependencies); the bare `python` may point elsewhere.
- Run with `PYTHONIOENCODING=utf-8` on Windows consoles (main.py also self-sets it).
- `pipeline_cache.pkl` is generated output (the dashboard reads it) — regenerate
  with `main.py`; not source.
- The Streamlit dashboard uses the current `width="stretch"` API (migrated off
  the deprecated `use_container_width`; verified via AppTest + the test suite).
- yfinance must be ≥0.2.66 — older versions fail every request with a bogus
  "rate limited" error (Yahoo auth change), which blocks `refresh_data.py`.
