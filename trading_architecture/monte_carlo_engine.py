import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ── Numba — graceful fallback ─────────────────────────────────────────────────
# When Numba is installed (`pip install numba`), the functions below are
# JIT-compiled to machine code on first call and run at C speed thereafter.
# When Numba is not installed, they run as normal Python functions — no errors,
# just slower. Install Numba once and the speedup is automatic.
try:
    from numba import njit
    _NUMBA = True
except ImportError:
    def njit(*args, **kwargs):          # transparent no-op decorator
        def _wrap(fn): return fn
        return _wrap(args[0]) if args and callable(args[0]) else _wrap
    _NUMBA = False


# ── Numba-compiled core functions ─────────────────────────────────────────────

@njit
def _equity_from_returns(returns, initial):
    """
    Convert a daily-return array into a compounded equity curve.
    Replaces the Python for-loop with a JIT-compiled version.
    Pure numpy cumprod is used as fallback when Numba is absent.
    """
    n      = len(returns)
    equity = np.empty(n)
    equity[0] = initial * (1.0 + returns[0])
    for t in range(1, n):
        equity[t] = equity[t - 1] * (1.0 + returns[t])
    return equity


@njit
def _block_bootstrap_core(returns, n, block_length, horizon, starts):
    """
    Block bootstrap using pre-generated start positions.
    Called once per simulation — JIT makes the while-loop overhead negligible.
    `starts` is a pre-allocated array of random integers passed in from numpy.
    """
    path  = np.empty(horizon)
    count = 0
    idx   = 0
    while count < horizon:
        start = starts[idx % len(starts)]
        for j in range(block_length):
            if count >= horizon:
                break
            path[count] = returns[(start + j) % n]
            count += 1
        idx += 1
    return path


@njit
def _carry_position(raw_signal, zscore, stop_z, exit_z):
    """
    Stateful position carry-forward for mean-reversion strategies.
    Replaces iterrows / for-i-range loops in MR, Expanded MR, Vol strategy.

    raw_signal : int8 array  (-1, 0, +1)
    zscore     : float array
    stop_z     : float  — absolute z threshold to cut position
    exit_z     : float  — z threshold to exit (toward zero)
    Returns    : int8 array of carried positions
    """
    n         = len(raw_signal)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)

    for i in range(n):
        z   = zscore[i]
        raw = raw_signal[i]

        if z != z:          # NaN check (NaN != NaN)
            positions[i] = np.int8(0)
            continue

        if abs(z) > stop_z:
            position = np.int8(0)
        elif position == np.int8(1) and z >= -exit_z:
            position = np.int8(0)
        elif position == np.int8(-1) and z <= exit_z:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0):
            position = raw

        positions[i] = position

    return positions


@njit
def _carry_rsi_position(rsi, raw_signal, exit_low, exit_high):
    """Stateful carry-forward for RSI-based position logic."""
    n         = len(rsi)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)

    for i in range(n):
        r   = rsi[i]
        raw = raw_signal[i]

        if r != r:
            positions[i] = np.int8(0)
            continue

        if position == np.int8(1) and r >= exit_low:
            position = np.int8(0)
        elif position == np.int8(-1) and r <= exit_high:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0):
            position = raw

        positions[i] = position

    return positions


@njit
def _carry_bb_position(price, raw_signal, exit_upper, exit_lower):
    """Stateful carry-forward for Bollinger Band position logic."""
    n         = len(price)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)

    for i in range(n):
        pr  = price[i]
        raw = raw_signal[i]
        eu  = exit_upper[i]
        el  = exit_lower[i]

        if pr != pr or eu != eu:
            positions[i] = np.int8(0)
            continue

        if position == np.int8(1) and pr >= el:
            position = np.int8(0)
        elif position == np.int8(-1) and pr <= eu:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0):
            position = raw

        positions[i] = position

    return positions


@njit
def _carry_vol_position(raw_signal, vol_regime_high):
    """
    Stateful carry-forward for volatility strategy position logic.
    vol_regime_high : bool array — True when regime is high_expanding or high_compressing
    """
    n         = len(raw_signal)
    positions = np.empty(n, dtype=np.int8)
    position  = np.int8(0)

    for i in range(n):
        raw  = raw_signal[i]
        high = vol_regime_high[i]

        if position == np.int8(1) and high:
            position = np.int8(0)
        elif position == np.int8(-1) and not high:
            position = np.int8(0)
        elif raw != np.int8(0) and position == np.int8(0):
            position = raw

        positions[i] = position

    return positions


@njit
def _ewma_vol_core(returns, lam, annualise_factor):
    """
    EWMA variance recursion — the tightest inner loop in the vol strategy.
    sigma_t^2 = lambda * sigma_{t-1}^2 + (1-lambda) * r_{t-1}^2
    """
    n    = len(returns)
    ewma = np.zeros(n)
    if n > 0:
        ewma[0] = returns[0] * returns[0]
    for t in range(1, n):
        ewma[t] = lam * ewma[t - 1] + (1.0 - lam) * returns[t - 1] * returns[t - 1]
    return np.sqrt(ewma) * np.sqrt(annualise_factor)


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class MonteCarloParams:

    # --- Simulation volume ---
    n_simulations:        int   = 5000    # Number of resampled return paths

    # --- Bootstrap method ---
    # "block"       : block bootstrap — preserves short-term autocorrelation
    # "reshuffle"   : pure random reshuffle (i.i.d. assumption)
    # "stationary"  : stationary bootstrap with random block lengths (most rigorous)
    method:               str   = "block"

    # Block length for block bootstrap (days)
    # Rule of thumb: sqrt(n_days) — for 252d history, ~16d blocks
    block_length:         int   = 15

    # For stationary bootstrap: geometric distribution mean block length
    stationary_p:         float = 0.1    # Mean block = 1/p = 10 days

    # --- Simulation horizon ---
    horizon_days:         int   = 252    # Simulate 1 year forward

    # --- Confidence intervals ---
    confidence_levels:    list  = field(default_factory=lambda: [0.05, 0.25, 0.50, 0.75, 0.95])

    # --- Stress scenarios ---
    run_stress:           bool  = True
    stress_vol_multiplier: float = 2.0   # Scale returns by this in stress scenario
    stress_drawdown_shock: float = -0.15  # Add a one-time shock of this magnitude

    # --- Output ---
    verbose:              bool  = True


# ============================================================
#  RETURN SAMPLER
# ============================================================

class ReturnSampler:
    """
    Generates resampled return paths using three methods:

    1. Block Bootstrap
    ─────────────────
    Draws contiguous blocks of historical returns and stitches them
    together to form a new path. This preserves short-term serial
    correlation (momentum/mean-reversion within blocks) while
    destroying the long-run structure.

    Why blocks matter: a pure daily reshuffle treats every day as
    independent. But returns have autocorrelation — a bad day often
    follows a bad day. Block bootstrap respects this local dependence.

    2. Random Reshuffle (i.i.d.)
    ──────────────────────────
    Randomly permutes all historical daily returns. Simplest method.
    Assumes returns are i.i.d. — no autocorrelation. Appropriate
    when you want to test pure parameter sensitivity stripped of
    sequence effects.

    3. Stationary Bootstrap
    ───────────────────────
    Like block bootstrap but with random block lengths drawn from a
    geometric distribution. More statistically rigorous — avoids
    artificially assuming a fixed block length. Each block has a
    probability p of ending at each step (geometric mean = 1/p).
    """

    def __init__(self, params: MonteCarloParams):
        self.p = params

    def sample(
        self,
        returns:  np.ndarray,
        rng:      np.random.Generator,
    ) -> np.ndarray:
        """
        Returns a resampled return array of length horizon_days.
        """
        method = self.p.method
        n      = len(returns)
        h      = self.p.horizon_days

        if method == "reshuffle":
            return self._reshuffle(returns, h, rng)
        elif method == "block":
            return self._block_bootstrap(returns, h, rng)
        elif method == "stationary":
            return self._stationary_bootstrap(returns, h, rng)
        else:
            return self._block_bootstrap(returns, h, rng)

    def _reshuffle(self, returns, h, rng):
        idx = rng.integers(0, len(returns), size=h)
        return returns[idx]

    def _block_bootstrap(self, returns, h, rng):
        n      = len(returns)
        b      = self.p.block_length
        # Pre-generate all random start positions — avoids Python rng calls inside loop
        n_starts = (h // b + 4) * 2
        starts   = rng.integers(0, max(1, n - b), size=n_starts).astype(np.int64)
        if _NUMBA:
            return _block_bootstrap_core(returns, n, b, h, starts)
        # Vectorised numpy fallback — no Python list.extend overhead
        out   = np.empty(h)
        count = 0
        for s in starts:
            take = min(b, h - count)
            out[count:count + take] = returns[s:s + take]
            count += take
            if count >= h:
                break
        return out

    def _stationary_bootstrap(self, returns, h, rng):
        n    = len(returns)
        p    = self.p.stationary_p
        path = []
        pos  = rng.integers(0, n)
        while len(path) < h:
            path.append(returns[pos])
            if rng.random() < p:
                pos = rng.integers(0, n)   # start new block
            else:
                pos = (pos + 1) % n         # continue current block
        return np.array(path[:h])


# ============================================================
#  EQUITY CURVE SIMULATOR
# ============================================================

class EquityCurveSimulator:
    """
    Takes a return sampler and produces n_simulations equity curves.

    Each simulation:
    1. Resample daily returns using the chosen bootstrap method
    2. Compound into an equity curve starting at 1.0
    3. Compute backtest metrics on that curve

    The resulting distribution of Sharpe ratios, max drawdowns, and
    final returns answers: "How much of our backtest performance is
    due to the parameter choices vs the specific sequence of returns?"
    """

    def __init__(self, params: MonteCarloParams):
        self.p       = params
        self.sampler = ReturnSampler(params)

    def simulate(
        self,
        returns:          np.ndarray,
        initial_capital:  float = 100_000,
    ) -> dict:
        """
        Parameters
        ----------
        returns : array of daily returns (not equity curve — the daily p&l)
        initial_capital : starting equity

        Returns
        -------
        dict with simulated metrics distributions and percentiles
        """
        p        = self.p
        n_sim    = p.n_simulations
        horizon  = p.horizon_days
        rng      = np.random.default_rng(seed=42)

        # Pre-allocate results
        final_returns    = np.empty(n_sim)
        sharpes          = np.empty(n_sim)
        max_drawdowns    = np.empty(n_sim)
        sortinos         = np.empty(n_sim)
        calmar_ratios    = np.empty(n_sim)
        terminal_equity  = np.empty(n_sim)

        # Store all equity paths for percentile fan chart
        all_paths = np.empty((n_sim, horizon))

        # Pre-collect all sampled return paths into a matrix then vectorise metrics
        # This eliminates Python interpreter overhead from the per-simulation metric calls
        all_sampled = np.empty((n_sim, horizon))
        for i in range(n_sim):
            all_sampled[i] = self.sampler.sample(returns, rng)

        # Vectorised equity curves: shape (n_sim, horizon)
        # cumprod across axis=1 compounds each row independently
        all_equity = np.empty((n_sim, horizon))
        all_equity[:, 0] = initial_capital * (1.0 + all_sampled[:, 0])
        cum = np.cumprod(1.0 + all_sampled[:, 1:], axis=1)
        all_equity[:, 1:] = all_equity[:, 0:1] * cum
        all_paths = all_equity / initial_capital  # normalise

        # Vectorised terminal returns
        terminal_equity = all_equity[:, -1]
        raw_ret         = terminal_equity / initial_capital - 1.0
        ann_r_vec       = (1.0 + raw_ret) ** (252.0 / horizon) - 1.0
        final_returns   = raw_ret

        # Vectorised Sharpe: shape (n_sim,)
        rf_daily   = 0.05 / 252
        excess_all = all_sampled - rf_daily
        means_v    = excess_all.mean(axis=1)
        stds_v     = excess_all.std(axis=1)
        sharpes    = np.where(stds_v > 0, means_v / stds_v * np.sqrt(252), 0.0)

        # Vectorised Sortino
        downside_sq = np.where(excess_all < 0, excess_all ** 2, 0.0)
        down_std_v  = np.sqrt(downside_sq.mean(axis=1))
        sortinos    = np.where(down_std_v > 1e-9,
                               means_v / down_std_v * np.sqrt(252), 0.0)

        # Vectorised max drawdown — running max per row then min of dd
        running_max    = np.maximum.accumulate(all_equity, axis=1)
        dd_matrix      = (all_equity - running_max) / running_max
        max_drawdowns  = dd_matrix.min(axis=1)

        # Calmar ratios
        calmar_ratios  = np.where(
            max_drawdowns != 0, ann_r_vec / np.abs(max_drawdowns), 0.0
        )

        # Percentile fan chart (5th/25th/50th/75th/95th)
        fan = {}
        for q in p.confidence_levels:
            fan[f"p{int(q*100):02d}"] = np.percentile(all_paths, q * 100, axis=0)

        return {
            "n_simulations":    n_sim,
            "horizon_days":     horizon,

            # Distributions
            "final_returns":    final_returns,
            "sharpes":          sharpes,
            "max_drawdowns":    max_drawdowns,
            "sortinos":         sortinos,
            "calmar_ratios":    calmar_ratios,
            "terminal_equity":  terminal_equity,

            # Equity fan chart
            "fan_chart":        fan,
            "all_paths":        all_paths,

            # Percentile summary
            "summary":          self._summary_table(
                final_returns, sharpes, max_drawdowns, sortinos, calmar_ratios, p.confidence_levels
            ),
        }

    def _returns_to_equity(self, returns, initial):
        # Numba JIT when available; pure numpy cumprod fallback (both fast)
        if _NUMBA:
            return _equity_from_returns(returns, float(initial))
        equity     = np.empty(len(returns))
        equity[0]  = initial * (1.0 + returns[0])
        cum        = np.cumprod(1.0 + returns[1:])
        equity[1:] = equity[0] * cum
        return equity

    def _sharpe(self, returns, rf_daily=0.05/252):
        excess = returns - rf_daily
        std    = np.std(excess)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * np.sqrt(252))

    def _sortino(self, returns, rf_daily=0.05/252):
        excess     = returns - rf_daily
        downside   = excess[excess < 0]
        down_std   = np.std(downside) if len(downside) > 0 else 1e-9
        return float(np.mean(excess) / down_std * np.sqrt(252))

    def _max_drawdown(self, equity):
        peak = np.maximum.accumulate(equity)
        dd   = (equity - peak) / peak
        return float(dd.min())

    def _summary_table(self, rets, sharpes, mdds, sortinos, calmars, levels):
        rows = {}
        for series, name in [
            (rets,    "Final_Return_%"),
            (sharpes, "Sharpe_Ratio"),
            (mdds,    "Max_Drawdown_%"),
            (sortinos,"Sortino_Ratio"),
            (calmars, "Calmar_Ratio"),
        ]:
            rows[name] = {
                "mean":   round(float(np.mean(series)), 4),
                "std":    round(float(np.std(series)),  4),
                "min":    round(float(np.min(series)),  4),
                "max":    round(float(np.max(series)),  4),
            }
            for q in levels:
                rows[name][f"p{int(q*100):02d}"] = round(float(np.percentile(series, q * 100)), 4)
        return rows


# ============================================================
#  STRESS TESTER
# ============================================================

class StressTester:
    """
    Applies structured stress scenarios to the historical return stream
    before running Monte Carlo — tests portfolio behaviour under
    conditions worse than anything observed in the backtest history.

    Scenarios
    ---------
    1. Vol shock:    multiply all returns by stress_vol_multiplier (e.g. 2x)
                     simulates a regime like March 2020 or Oct 2008
    2. Drawdown shock: inject a single large negative return at a random
                       point in each simulation
    3. Combined:     both simultaneously — worst-case scenario

    Why this matters
    ----------------
    A backtest on 2016–2026 data does not contain many truly extreme
    events. Monte Carlo on the same data inherits that limitation.
    Stress testing deliberately breaks the return distribution to see
    what happens when the system is hit harder than history suggests.
    """

    def __init__(self, params: MonteCarloParams):
        self.p = params

    def apply_vol_shock(self, returns: np.ndarray) -> np.ndarray:
        """Scale all returns by stress_vol_multiplier."""
        return returns * self.p.stress_vol_multiplier

    def apply_drawdown_shock(self, returns: np.ndarray) -> np.ndarray:
        """Insert a single large negative return at a random position."""
        shocked = returns.copy()
        rng     = np.random.default_rng(seed=99)
        pos     = rng.integers(0, len(returns))
        shocked[pos] = self.p.stress_drawdown_shock
        return shocked

    def apply_combined(self, returns: np.ndarray) -> np.ndarray:
        return self.apply_drawdown_shock(self.apply_vol_shock(returns))


# ============================================================
#  SHARPE SIGNIFICANCE TESTER
# ============================================================

class SharpeSignificanceTester:
    """
    Tests whether the observed Sharpe ratio is statistically significant
    or could have arisen by chance from a reshuffled zero-alpha strategy.

    Method (bootstrap p-value)
    --------------------------
    1. Record the observed Sharpe from the actual backtest
    2. Reshuffle the return series randomly n_simulations times
    3. Compute Sharpe on each reshuffled series
    4. p-value = fraction of reshuffled Sharpes >= observed Sharpe

    If p-value < 0.05 : the Sharpe is unlikely to be due to chance
    If p-value >= 0.05: the observed performance could be random luck

    This is a critical sanity check. A strategy with Sharpe = 1.5 on
    your specific 10-year period might have p-value = 0.20, meaning
    20% of random reshufflings produce an equally good result —
    that's not a real edge, that's noise.
    """

    def __init__(self, params: MonteCarloParams):
        self.p = params

    def test(
        self,
        returns:         np.ndarray,
        observed_sharpe: float,
    ) -> dict:
        """
        Parameters
        ----------
        returns          : daily returns from actual backtest
        observed_sharpe  : the Sharpe ratio computed on the actual sequence

        Returns
        -------
        dict with p_value, null_distribution, and interpretation
        """
        rng     = np.random.default_rng(seed=42)
        n_sim   = self.p.n_simulations
        sampler = ReturnSampler(self.p)

        # Vectorised null distribution:
        # Build (n_sim × n_returns) matrix of shuffled rows at once,
        # then compute all Sharpe ratios in a single numpy pass.
        n_ret   = len(returns)
        # Generate all permutation indices in one call — shape (n_sim, n_ret)
        idx_mat = np.argsort(rng.random((n_sim, n_ret)), axis=1)
        shuffled_mat = returns[idx_mat]          # fancy index: all shuffles at once
        rf_d         = 0.05 / 252
        exc_mat      = shuffled_mat - rf_d
        means_n      = exc_mat.mean(axis=1)
        stds_n       = exc_mat.std(axis=1)
        null_sharpes = np.where(stds_n > 0, means_n / stds_n * np.sqrt(252), 0.0)

        p_value     = float((null_sharpes >= observed_sharpe).mean())
        significant = p_value < 0.05

        return {
            "observed_sharpe":  round(observed_sharpe, 4),
            "null_mean":        round(float(null_sharpes.mean()), 4),
            "null_std":         round(float(null_sharpes.std()),  4),
            "p_value":          round(p_value, 4),
            "significant":      significant,
            "interpretation":   (
                f"Sharpe={observed_sharpe:.3f} is SIGNIFICANT (p={p_value:.3f}) — "
                f"unlikely to be random luck."
                if significant else
                f"Sharpe={observed_sharpe:.3f} is NOT significant (p={p_value:.3f}) — "
                f"{p_value*100:.1f}% of random reshufflings match or beat this."
            ),
            "null_distribution": null_sharpes,
        }

    def _sharpe(self, returns, rf=0.05/252):
        excess = returns - rf
        std    = np.std(excess)
        return float(np.mean(excess) / std * np.sqrt(252)) if std > 0 else 0.0


# ============================================================
#  MONTE CARLO ENGINE — MAIN CLASS
# ============================================================

class MonteCarloEngine:
    """
    Full Monte Carlo stress-testing and bootstrap validation engine.

    Three primary functions:

    1. run_bootstrap(equity_curve)
       ────────────────────────────
       Resamples the return series n_simulations times and computes the
       full distribution of performance metrics. Answers: "What range
       of outcomes was plausible given this history?"

    2. run_stress(equity_curve)
       ─────────────────────────
       Applies vol shock + drawdown shock to the returns before
       bootstrapping. Answers: "What happens in a worse-than-history
       environment?"

    3. test_sharpe_significance(equity_curve, observed_sharpe)
       ──────────────────────────────────────────────────────
       Bootstrap p-value test. Answers: "Is this Sharpe real or luck?"

    Usage
    -----
    engine = MonteCarloEngine(params)
    result = engine.run(equity_curve)
    result["base"]["summary"]          # metric distributions under base scenario
    result["stress"]["summary"]        # metric distributions under stress
    result["sharpe_test"]["p_value"]   # significance of observed Sharpe
    """

    def __init__(self, params: Optional[MonteCarloParams] = None):
        self.p           = params or MonteCarloParams()
        self.simulator   = EquityCurveSimulator(self.p)
        self.stress      = StressTester(self.p)
        self.sig_tester  = SharpeSignificanceTester(self.p)

    # ----------------------------------------------------------
    def run(
        self,
        equity_curve:     pd.Series,
        strategy_name:    str = "Strategy",
    ) -> dict:
        """
        Full pipeline on a single equity curve.

        Parameters
        ----------
        equity_curve : pd.Series of equity values (not returns)
        strategy_name : label for output

        Returns
        -------
        dict with base, stress, and sharpe_test results
        """
        p = self.p

        returns = equity_curve.pct_change(fill_method=None).dropna().values
        if len(returns) < 30:
            print(f"  [MC] {strategy_name}: insufficient return history "
                  f"({len(returns)} days). Skipping.")
            return {}

        observed_sharpe = self._sharpe(returns)

        if p.verbose:
            print(f"\n  [MC] {strategy_name} | "
                  f"{len(returns)} days | "
                  f"Observed Sharpe={observed_sharpe:.3f} | "
                  f"Method={p.method} | "
                  f"N={p.n_simulations:,}")

        # ── Base scenario ────────────────────────────────────
        if p.verbose:
            print(f"  [MC] Running base bootstrap ({p.method})...")
        base = self.simulator.simulate(returns)

        # ── Stress scenario ───────────────────────────────────
        stress_result = {}
        if p.run_stress:
            if p.verbose:
                print(f"  [MC] Running stress scenario "
                      f"(vol x{p.stress_vol_multiplier}, "
                      f"shock={p.stress_drawdown_shock*100:.0f}%)...")
            stressed_returns = self.stress.apply_combined(returns)
            stress_result    = self.simulator.simulate(stressed_returns)

        # ── Sharpe significance ───────────────────────────────
        if p.verbose:
            print(f"  [MC] Testing Sharpe significance...")
        sig = self.sig_tester.test(returns, observed_sharpe)

        if p.verbose:
            self._print_summary(strategy_name, base, stress_result, sig)

        return {
            "strategy":       strategy_name,
            "observed_sharpe": observed_sharpe,
            "n_returns":      len(returns),
            "base":           base,
            "stress":         stress_result,
            "sharpe_test":    sig,
        }

    # ----------------------------------------------------------
    def run_portfolio(
        self,
        equity_curves: dict,
    ) -> dict:
        """
        Runs full MC on each strategy's equity curve.

        Parameters
        ----------
        equity_curves : {strategy_name: pd.Series of equity}

        Returns
        -------
        dict of {strategy_name: mc_result}
        """
        results = {}
        for name, curve in equity_curves.items():
            if curve is not None and len(curve) > 30:
                results[name] = self.run(curve, strategy_name=name)
        return results

    # ----------------------------------------------------------
    def _sharpe(self, returns, rf=0.05/252):
        excess = returns - rf
        std    = np.std(excess)
        return float(np.mean(excess) / std * np.sqrt(252)) if std > 0 else 0.0

    # ----------------------------------------------------------
    def _print_summary(self, name, base, stress, sig):
        print(f"\n  ── {name} MC Summary ──")

        s = base["summary"]
        print(f"  Base scenario ({self.p.n_simulations:,} sims, "
              f"{self.p.horizon_days}d horizon):")
        print(f"    Sharpe   : mean={s['Sharpe_Ratio']['mean']:>7.3f}  "
              f"p05={s['Sharpe_Ratio']['p05']:>7.3f}  "
              f"p95={s['Sharpe_Ratio']['p95']:>7.3f}")
        print(f"    Return % : mean={s['Final_Return_%']['mean']*100:>6.2f}%  "
              f"p05={s['Final_Return_%']['p05']*100:>6.2f}%  "
              f"p95={s['Final_Return_%']['p95']*100:>6.2f}%")
        print(f"    Max DD % : mean={s['Max_Drawdown_%']['mean']*100:>6.2f}%  "
              f"p05={s['Max_Drawdown_%']['p05']*100:>6.2f}%  "
              f"p95={s['Max_Drawdown_%']['p95']*100:>6.2f}%")

        if stress:
            ss = stress["summary"]
            print(f"  Stress scenario:")
            print(f"    Sharpe   : mean={ss['Sharpe_Ratio']['mean']:>7.3f}  "
                  f"p05={ss['Sharpe_Ratio']['p05']:>7.3f}")
            print(f"    Max DD % : mean={ss['Max_Drawdown_%']['mean']*100:>6.2f}%  "
                  f"p05={ss['Max_Drawdown_%']['p05']*100:>6.2f}%")

        print(f"  Sharpe significance: {sig['interpretation']}")
