import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class BacktestParams:

    # --- Capital ---
    initial_capital: float = 100_000.0     # Starting portfolio value ($)
    capital_per_trade: float = 0.10        # Fraction of capital per trade (10%)

    # --- Costs ---
    transaction_cost_pct: float = 0.001    # 0.10% per trade (each leg)
    slippage_pct: float = 0.0005           # 0.05% slippage per trade

    # --- Risk ---
    max_drawdown_limit: float = 0.20       # Stop trading if drawdown exceeds 20%

    # --- Benchmark / cash economics ---
    risk_free_rate: float = 0.05           # Annual risk-free rate (for Sharpe)
    trading_days_per_year: int = 252
    # T-bill sweep: idle cash earns risk_free_rate daily. Without this the
    # equity curve bleeds the full benchmark rate against Sharpe by
    # construction (idle capital earns 0 while the benchmark assumes cash
    # yields rf), making "Sharpe >= 0" unreachable for any low-deployment
    # strategy regardless of trade quality. With it, Sharpe measures what it
    # should: value added OVER holding T-bills.
    cash_interest: bool = True

    # --- Volatility targeting ---
    use_vol_targeting: bool  = True        # Scale position size by spread volatility
    vol_target_pct:    float = 0.01        # Target 1% daily portfolio vol per trade
    vol_sizing_window: int   = 20          # Rolling window for spread vol estimate

    # --- Multi-pair scan parallelism (MultiPairBacktester.run_all) ---
    # Scale-gated like the screener: below mpb_parallel_min pairs the scan is
    # serial (small universes stay bit-identical with zero pool overhead).
    mpb_n_jobs:       int = -1             # ProcessPool cores (-1 = all)
    mpb_max_workers:  int = 8              # cap on spawned interpreters
    mpb_parallel_min: int = 64             # parallelise only above this many pairs


# ============================================================
#  TRADE LOG
# ============================================================

@dataclass
class Trade:
    entry_date:    object
    exit_date:     object
    direction:     int       #  1 = long spread,  -1 = short spread
    entry_price:   float
    exit_price:    float
    pnl:           float
    pnl_pct:       float
    duration_days: int
    position_size: float     # actual dollar size after vol targeting


# ============================================================
#  VOLATILITY TARGET SIZER
# ============================================================

class VolTargetSizer:
    """
    Sizes each trade so it risks a consistent dollar amount of volatility,
    rather than a flat fraction of capital.

    Formula
    -------
    spread_vol   = rolling std of spread returns over vol_sizing_window
    position_$   = (vol_target_pct × capital) / spread_vol

    Effect
    ------
    High vol environment  → smaller position (same vol risk in $ terms)
    Low  vol environment  → larger  position (same vol risk in $ terms)
    Position is then capped at capital_per_trade as an upper limit.

    Why this matters
    ----------------
    A flat 10% position in a 40% annualised vol spread risks 4× more
    than the same position in a 10% vol spread. Vol targeting equalises
    the actual risk taken on every trade regardless of market conditions.
    """

    def __init__(self, params: BacktestParams):
        self.p = params

    def compute_sizes(self, spread: pd.Series, capital_series: pd.Series) -> pd.Series:
        """
        Returns a Series of position sizes ($ amount) aligned to spread index.

        Parameters
        ----------
        spread         : the spread price series
        capital_series : rolling capital level at each date
        """
        p = self.p

        # Daily returns of spread
        spread_returns = spread.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

        # Rolling volatility of spread returns (annualised)
        rolling_vol = spread_returns.rolling(p.vol_sizing_window).std() * np.sqrt(p.trading_days_per_year)

        # Replace zero/nan vol with a safe fallback
        rolling_vol = rolling_vol.replace(0, np.nan).bfill().fillna(0.20)

        # Vol-targeted size: capital × vol_target / spread_vol
        vol_sized = (capital_series * p.vol_target_pct) / rolling_vol

        # Cap at flat capital_per_trade fraction as upper bound
        max_size  = capital_series * p.capital_per_trade
        sized     = vol_sized.clip(upper=max_size)

        return sized


# ============================================================
#  BACKTEST ENGINE
# ============================================================

class BacktestEngine:
    """
    Simulates PnL from a signal series produced by any strategy module.

    Usage
    -----
    engine  = BacktestEngine(params)
    result  = engine.run(result_dict)   # result_dict from strategy.run()
    report  = result["report"]
    """

    def __init__(self, params: Optional[BacktestParams] = None):
        self.params = params or BacktestParams()

    # ----------------------------------------------------------
    def run(self, strategy_result: dict) -> dict:

        spread   = strategy_result["spread"]
        signals  = strategy_result["signals"]
        asset_y  = strategy_result["asset_y"]
        asset_x  = strategy_result["asset_x"]

        if signals is None or signals.empty:
            return self._empty_result(asset_y, asset_x)

        positions = signals["position"].fillna(0)

        equity_curve, trades = self._simulate(spread, positions)

        report = self._compute_metrics(equity_curve, trades)

        return {
            "asset_y":      asset_y,
            "asset_x":      asset_x,
            "equity_curve": equity_curve,
            "trades":       trades,
            "report":       report,
        }

    # ----------------------------------------------------------
    def _simulate(
        self,
        spread:    pd.Series,
        positions: pd.Series,
    ) -> tuple[pd.DataFrame, list[Trade]]:

        p       = self.params
        capital = p.initial_capital

        trades        = []
        peak          = capital
        stopped       = False

        pos_prev      = 0
        entry_price   = None
        entry_date    = None
        direction     = 0
        entry_size    = 0.0

        dates         = spread.index
        n             = len(dates)

        # ── Pull everything into raw NumPy arrays before the loop ───
        # The per-bar simulation is inherently sequential (path-dependent
        # capital, trade state, drawdown circuit-breaker), but pandas
        # scalar access (spread.iloc[i], positions.iloc[i]) inside the loop
        # was the dominant cost — each call rebuilds an indexer object.
        # Indexing plain ndarrays is ~100x cheaper and bit-identical.
        price_arr = spread.to_numpy(dtype=float)
        # Align positions to the spread index (fill gaps with 0) so that
        # pos_arr[i] corresponds to date i exactly as the old per-date lookup did.
        pos_arr   = positions.reindex(dates).fillna(0).to_numpy()

        eq_arr = np.empty(n, dtype=float)
        dd_arr = np.empty(n, dtype=float)

        # ── Pre-compute vol-targeted sizes ONCE before the loop ─────
        # Rolling std is O(n·w) when computed inside the loop because
        # pct_change().rolling().std() recalculates the full window each step.
        # Pre-computing it once reduces this to a single O(n) vectorised pass.
        if p.use_vol_targeting:
            spread_ret     = spread.pct_change(fill_method=None)
            rolling_vol    = (
                spread_ret.rolling(p.vol_sizing_window).std()
                * np.sqrt(p.trading_days_per_year)
            ).clip(lower=0.001)
            # Base size = vol_target_pct / vol — capital scaling applied per step
            base_vol_sizes = (p.vol_target_pct / rolling_vol).fillna(0).to_numpy(dtype=float)
        else:
            base_vol_sizes = None

        flat_frac = p.capital_per_trade
        cost_rate = p.transaction_cost_pct + p.slippage_pct
        rf_daily  = (p.risk_free_rate / p.trading_days_per_year
                     if p.cash_interest else 0.0)

        for i in range(n):

            # ── Overnight interest on idle cash (T-bill sweep) ──
            # Accrues on the state held since the previous bar: full capital
            # when flat or halted (halt = liquidated to cash), capital minus
            # deployed notional while a position is open.
            if rf_daily and i > 0:
                in_pos = (pos_prev != 0) and not stopped
                idle   = capital - entry_size if in_pos else capital
                if idle > 0:
                    capital += idle * rf_daily

            price = price_arr[i]
            pos   = pos_arr[i]

            if stopped:
                if capital > peak:
                    peak = capital
                eq_arr[i] = capital
                dd_arr[i] = (peak - capital) / peak
                continue

            # ── Determine trade size ─────────────────────────
            if base_vol_sizes is not None:
                trade_size = base_vol_sizes[i] * capital
                flat_size  = capital * flat_frac
                if trade_size > flat_size:
                    trade_size = flat_size
            else:
                trade_size = capital * flat_frac

            # Guard: if vol targeting produced NaN, fall back to flat sizing
            if np.isnan(trade_size) or trade_size <= 0:
                trade_size = capital * flat_frac

            # ── Position transitions ─────────────────────────
            # 2026-07-19 fix: handle CLOSE before OPEN on any transition so a
            # direct sign flip (+1 → −1 with no flat bar between) books the
            # old trade and opens the new one. The previous open-elif-close
            # structure required passing through 0: on a flip NEITHER branch
            # fired, the original position silently persisted, and P&L was
            # eventually booked with the stale direction and entry price.
            # 0→x and x→0 paths are bit-identical to the old logic.
            if pos != pos_prev:

                # ── CLOSE existing position ──────────────────
                if pos_prev != 0:
                    if entry_price is not None and entry_price != 0:
                        raw_return = (price - entry_price) / abs(entry_price)
                        pnl_pct    = direction * raw_return
                        pnl        = pnl_pct * entry_size

                        cost       = entry_size * cost_rate
                        net_pnl    = pnl - cost
                        capital   += net_pnl

                        # Subtract two Timestamps → always get a Timedelta → .days is valid
                        delta    = dates[i] - entry_date
                        duration = int(delta.days) if hasattr(delta, 'days') else i

                        trades.append(Trade(
                            entry_date    = entry_date,
                            exit_date     = dates[i],
                            direction     = direction,
                            entry_price   = entry_price,
                            exit_price    = price,
                            pnl           = net_pnl,
                            pnl_pct       = pnl_pct,
                            duration_days = duration,
                            position_size = entry_size,
                        ))

                    entry_price = None
                    entry_date  = None
                    direction   = 0
                    entry_size  = 0.0

                # ── OPEN new position ────────────────────────
                if pos != 0:
                    capital    -= trade_size * cost_rate
                    entry_price = price
                    entry_date  = dates[i]
                    direction   = pos
                    entry_size  = trade_size

            # ── Drawdown circuit-breaker ──────────────────────
            if capital > peak:
                peak = capital
            drawdown = (peak - capital) / peak

            if drawdown > p.max_drawdown_limit:
                stopped = True
                print(f"  [!] Drawdown limit hit on {dates[i]} — strategy halted")

            eq_arr[i] = capital
            dd_arr[i] = drawdown
            pos_prev  = pos

        equity_df = pd.DataFrame(
            {"equity": eq_arr, "drawdown": dd_arr},
            index=pd.Index(dates, name="date"),
        )
        return equity_df, trades

    # ----------------------------------------------------------
    def _compute_metrics(
        self,
        equity_curve: pd.DataFrame,
        trades:       list[Trade],
    ) -> dict:

        p = self.params

        # 2026-07-19: only an EMPTY CURVE zeroes the report. Requiring closed
        # trades made any slow signal that never exits in-sample (e.g. carry's
        # constant top-yield long) report Sharpe 0.000 despite a full equity
        # history — the orchestrator couldn't tell "no edge" from "no closed
        # trades". Return/Sharpe/drawdown are curve-derived; only the
        # per-trade stats need trades and are individually guarded below.
        if equity_curve.empty:
            return self._empty_metrics()

        equity = equity_curve["equity"]

        # ── Returns ──────────────────────────────────────────
        daily_returns = equity.pct_change(fill_method=None).dropna()
        total_return  = (equity.iloc[-1] / equity.iloc[0]) - 1
        annual_return = (1 + total_return) ** (p.trading_days_per_year / len(equity)) - 1

        # ── Sharpe ───────────────────────────────────────────
        daily_rf = p.risk_free_rate / p.trading_days_per_year
        excess   = daily_returns - daily_rf
        sharpe   = (excess.mean() / excess.std()) * np.sqrt(p.trading_days_per_year) \
                   if excess.std() > 0 else 0.0

        # ── Sortino ──────────────────────────────────────────
        downside = excess[excess < 0]
        sortino  = (excess.mean() / downside.std()) * np.sqrt(p.trading_days_per_year) \
                   if len(downside) > 0 and downside.std() > 0 else 0.0

        # ── Drawdown ─────────────────────────────────────────
        max_drawdown = equity_curve["drawdown"].max()

        # ── Calmar ───────────────────────────────────────────
        calmar = annual_return / max_drawdown if max_drawdown > 0 else 0.0

        # ── Trade stats ───────────────────────────────────────
        winners      = [t for t in trades if t.pnl > 0]
        losers       = [t for t in trades if t.pnl <= 0]
        win_rate     = len(winners) / len(trades) if trades else 0.0
        avg_win      = np.mean([t.pnl for t in winners]) if winners else 0.0
        avg_loss     = np.mean([t.pnl for t in losers])  if losers  else 0.0
        profit_factor = (
            abs(sum(t.pnl for t in winners) / sum(t.pnl for t in losers))
            if losers and sum(t.pnl for t in losers) != 0
            else (np.inf if winners else 0.0)   # no trades at all → 0, not inf
        )

        avg_duration = np.mean([t.duration_days for t in trades]) if trades else 0.0
        avg_size     = np.mean([t.position_size for t in trades]) if trades else 0.0

        return {
            "total_return_pct":    round(total_return  * 100, 2),
            "annual_return_pct":   round(annual_return * 100, 2),
            "sharpe_ratio":        round(sharpe,  3),
            "sortino_ratio":       round(sortino, 3),
            "calmar_ratio":        round(calmar,  3),
            "max_drawdown_pct":    round(max_drawdown * 100, 2),
            "total_trades":        len(trades),
            "win_rate_pct":        round(win_rate * 100, 2),
            "avg_win":             round(avg_win,  2),
            "avg_loss":            round(avg_loss, 2),
            "profit_factor":       round(profit_factor, 3),
            "avg_trade_duration":  round(avg_duration, 1),
            "avg_position_size":   round(avg_size, 2),
            "final_capital":       round(equity.iloc[-1], 2),
        }

    # ----------------------------------------------------------
    def _empty_result(self, asset_y, asset_x):
        return {
            "asset_y":      asset_y,
            "asset_x":      asset_x,
            "equity_curve": pd.DataFrame(),
            "trades":       [],
            "report":       self._empty_metrics(),
        }

    def _empty_metrics(self):
        return {k: 0 for k in [
            "total_return_pct", "annual_return_pct", "sharpe_ratio",
            "sortino_ratio", "calmar_ratio", "max_drawdown_pct",
            "total_trades", "win_rate_pct", "avg_win", "avg_loss",
            "profit_factor", "avg_trade_duration", "avg_position_size", "final_capital",
        ]}


# ============================================================
#  MULTI-PAIR BACKTEST RUNNER
# ============================================================

class MultiPairBacktester:
    """
    Runs backtests across all pairs from scan_all_pairs()
    and returns a ranked summary ready to feed the Portfolio Orchestrator.
    """

    def __init__(self, strategy, backtest_params: Optional[BacktestParams] = None):
        self.strategy = strategy
        self.engine   = BacktestEngine(backtest_params)

    def run_all(self, passed_only: bool = True) -> pd.DataFrame:

        import itertools

        tickers = self.strategy.prices.columns.tolist()
        pairs   = list(itertools.combinations(tickers, 2))

        # Each pair's run+backtest is a pure function of (prices, params), so
        # the scan parallelises across processes without changing any value.
        # Gated to large universes: below mpb_parallel_min pairs (e.g. the
        # 6-ticker 15-pair set) the loop below runs exactly as it always has.
        reports = None
        if len(pairs) >= self.engine.params.mpb_parallel_min:
            reports = self._scan_process(pairs, passed_only)

        if reports is None:
            reports = []
            for asset_y, asset_x in pairs:
                strat_result = self.strategy.run(asset_y, asset_x)
                if passed_only and not strat_result["passed_filters"]:
                    reports.append(None)
                    continue
                reports.append(self.engine.run(strat_result)["report"])

        rows = []
        for (asset_y, asset_x), report in zip(pairs, reports):
            if report is None:
                continue
            rows.append({
                "Asset_Y":           asset_y,
                "Asset_X":           asset_x,
                "Sharpe":            report["sharpe_ratio"],
                "Sortino":           report["sortino_ratio"],
                "Calmar":            report["calmar_ratio"],
                "Total_Return_Pct":  report["total_return_pct"],
                "Annual_Return_Pct": report["annual_return_pct"],
                "Max_DD_Pct":        report["max_drawdown_pct"],
                "Win_Rate_Pct":      report["win_rate_pct"],
                "Total_Trades":      report["total_trades"],
                "Profit_Factor":     report["profit_factor"],
                "Avg_Duration_Days": report["avg_trade_duration"],
                "Avg_Position_Size": report["avg_position_size"],
                "Final_Capital":     report["final_capital"],
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Sharpe", ascending=False).reset_index(drop=True)
        return df

    # ----------------------------------------------------------
    def _scan_process(self, pairs: list, passed_only: bool):
        """
        Run the pair scan on a ProcessPool. Returns per-pair reports in `pairs`
        order (None where filtered out), or None to fall back to the serial
        loop (single core, pool spawn failure, unpicklable strategy).

        The strategy object and engine params ship once per worker via the
        pool initializer — not once per pair — so the payload cost is fixed.
        """
        import os
        p      = self.engine.params
        n_jobs = p.mpb_n_jobs if p.mpb_n_jobs > 0 else max(1, os.cpu_count() or 1)
        n_jobs = max(1, min(n_jobs, p.mpb_max_workers, len(pairs)))
        if n_jobs <= 1:
            return None

        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(
                max_workers=n_jobs, initializer=_mpb_init,
                initargs=(self.strategy, p, passed_only),
            ) as ex:
                chunk = max(1, len(pairs) // (n_jobs * 4))
                return list(ex.map(_mpb_run_pair, pairs, chunksize=chunk))
        except Exception as e:
            print(f"  [MPB] Process pool unavailable ({e}); running serial")
            return None


# ── Top-level pool workers (must be picklable — spawn on Windows) ──────────

_MPB_CTX: dict = {}


def _mpb_init(strategy, bt_params, passed_only):
    _MPB_CTX["strategy"]    = strategy
    _MPB_CTX["engine"]      = BacktestEngine(bt_params)
    _MPB_CTX["passed_only"] = passed_only


def _mpb_run_pair(pair):
    asset_y, asset_x = pair
    strat_result = _MPB_CTX["strategy"].run(asset_y, asset_x)
    if _MPB_CTX["passed_only"] and not strat_result["passed_filters"]:
        return None
    return _MPB_CTX["engine"].run(strat_result)["report"]
