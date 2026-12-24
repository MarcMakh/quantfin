import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from copy import deepcopy


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class MarkovRegimeParams:

    # --- Regime definition ---
    # Must match the regime names used in portfolio_orchestrator.py
    regimes: list = field(default_factory=lambda: [
        "HIGH_VOL", "TRENDING", "MEAN_REVERTING", "LOW_VOL", "UNKNOWN"
    ])

    # --- Transition matrix estimation ---
    # Minimum days of history needed to estimate transition probabilities
    min_history_days:       int   = 252

    # Rolling window for estimating transition matrix (None = use all history)
    transition_window:      Optional[int] = None

    # --- Monte Carlo simulation ---
    n_simulations:          int   = 10000   # Number of MC paths
    horizon_days:           int   = 63      # Forecast horizon (1 quarter)

    # --- Steady-state ---
    # Tolerance for steady-state convergence check
    steady_state_tol:       float = 1e-6

    # --- Allocation blending ---
    # When blend_mode is True, allocation is a weighted average across
    # regime-specific allocations, weighted by regime probabilities
    # rather than a hard switch to the most likely regime
    blend_allocations:      bool  = True

    # Minimum probability for a regime to contribute to blended allocation
    min_regime_prob:        float = 0.05

    # --- Output ---
    verbose:                bool  = True


# ============================================================
#  REGIME SEQUENCE BUILDER
# ============================================================

class RegimeSequenceBuilder:
    """
    Converts a history of detected regimes (one label per day) into
    a sequence suitable for estimating a Markov transition matrix.

    The RegimeDetector in portfolio_orchestrator.py gives you ONE
    regime label per run. This class takes that label applied to a
    rolling window of the price history to produce a per-day series.

    If you only have the current regime, it also provides a method
    to reconstruct a plausible historical sequence using the same
    RegimeDetector logic on rolling windows.
    """

    def __init__(self, params: MarkovRegimeParams):
        self.p = params

    def build_from_prices(
        self,
        prices:   pd.DataFrame,
        window:   int = 63,
        step:     int = 5,
    ) -> pd.Series:
        """
        Applies regime detection on rolling windows to produce a
        historical regime sequence.

        Parameters
        ----------
        prices : price DataFrame (all assets)
        window : rolling window size in days for each detection
        step   : step between detections (interpolates between)

        Returns
        -------
        pd.Series with DatetimeIndex and regime string per day
        """
        from portfolio_orchestrator import RegimeDetector, OrchestratorParams

        detector = RegimeDetector(OrchestratorParams())
        regime_points = {}

        idx  = prices.index
        n    = len(idx)

        for start in range(0, n - window, step):
            end    = start + window
            slice_ = prices.iloc[start:end]
            try:
                result = detector.detect(slice_)
                date   = idx[end - 1]
                # Detector returns "primary_regime" (a MarketRegime enum whose
                # .value is lower-case); this chain's states are UPPER-case.
                # The old result["regime"] KeyError was silently swallowed,
                # leaving the whole history UNKNOWN → degenerate matrix.
                reg = result.get("primary_regime", result.get("regime"))
                reg = getattr(reg, "value", reg)
                regime_points[date] = str(reg).upper()
            except Exception:
                continue

        if not regime_points:
            # fallback: everything UNKNOWN
            return pd.Series("UNKNOWN", index=idx)

        # Convert sparse points to daily series via forward-fill
        sparse = pd.Series(regime_points)
        daily  = sparse.reindex(idx).ffill().bfill()
        return daily

    def build_from_list(
        self,
        dates:   list,
        regimes: list,
    ) -> pd.Series:
        """Build from pre-existing date/regime pairs."""
        return pd.Series(dict(zip(dates, regimes)))


# ============================================================
#  TRANSITION MATRIX ESTIMATOR
# ============================================================

class TransitionMatrixEstimator:
    """
    Estimates the Markov transition matrix from a historical
    regime sequence.

    P[i, j] = probability of transitioning from regime i to regime j
              in one time step (one day).

    Estimated by counting observed transitions:
    P[i, j] = count(i → j) / count(i → any)

    Laplace smoothing is applied to avoid zero probabilities for
    transitions that have never been observed — a zero probability
    means the model will never allow that transition in simulation,
    which is overconfident.
    """

    def __init__(self, params: MarkovRegimeParams):
        self.p = params

    def estimate(
        self,
        sequence:       pd.Series,
        laplace_alpha:  float = 0.01,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        sequence      : pd.Series of regime strings
        laplace_alpha : smoothing constant (added to every transition count)

        Returns
        -------
        DataFrame of shape (n_regimes, n_regimes) — rows sum to 1.0
        """
        regimes = self.p.regimes
        n       = len(regimes)

        # Count matrix
        counts = pd.DataFrame(
            laplace_alpha,
            index   = regimes,
            columns = regimes,
        )

        seq = sequence.dropna().values
        for t in range(len(seq) - 1):
            from_r = seq[t]
            to_r   = seq[t + 1]
            if from_r in counts.index and to_r in counts.columns:
                counts.loc[from_r, to_r] += 1

        # Row-normalise to get probabilities
        row_sums = counts.sum(axis=1)
        P = counts.div(row_sums, axis=0)

        return P

    def steady_state(self, P: pd.DataFrame) -> pd.Series:
        """
        Computes the steady-state distribution of the Markov chain.

        The steady-state pi satisfies: pi @ P = pi

        Solved via eigenvalue decomposition of P^T.
        The eigenvector corresponding to eigenvalue 1 is the steady state.

        This tells you the long-run fraction of time spent in each regime
        regardless of starting state — useful for long-horizon allocation.
        """
        vals, vecs = np.linalg.eig(P.values.T)

        # Find eigenvalue closest to 1
        idx = np.argmin(np.abs(vals - 1.0))
        pi  = vecs[:, idx].real
        pi  = np.abs(pi)
        pi  = pi / pi.sum()

        return pd.Series(pi, index=P.index)

    def mean_sojourn_times(self, P: pd.DataFrame) -> pd.Series:
        """
        Expected number of days spent in each regime before transitioning.
        For regime i: E[sojourn] = 1 / (1 - P[i, i])
        """
        diag = pd.Series(np.diag(P.values), index=P.index)
        return 1.0 / (1.0 - diag).replace(0, np.nan)


# ============================================================
#  MONTE CARLO SIMULATOR
# ============================================================

class MarkovMonteCarloSimulator:
    """
    Simulates future regime paths using the estimated Markov chain.

    For each simulation:
    1. Start from the current regime
    2. At each step, sample the next regime from the transition row
    3. Record the full path of regimes over the horizon

    Outputs
    -------
    - regime_paths    : (n_simulations × horizon_days) array of regime strings
    - regime_probs    : probability of being in each regime at each future day
    - terminal_probs  : probability distribution over regimes at horizon end
    - most_likely_path: single most likely regime sequence (Viterbi-like)
    """

    def __init__(self, params: MarkovRegimeParams):
        self.p = params

    def simulate(
        self,
        P:               pd.DataFrame,
        current_regime:  str,
    ) -> dict:
        p       = self.p
        regimes = p.regimes
        n_reg   = len(regimes)
        reg_idx = {r: i for i, r in enumerate(regimes)}

        n_sim   = p.n_simulations
        horizon = p.horizon_days
        P_arr   = P.values

        # Starting state index
        if current_regime not in reg_idx:
            current_regime = "UNKNOWN"
        start_idx = reg_idx[current_regime]

        # Simulate paths
        paths = np.empty((n_sim, horizon), dtype=int)
        states = np.full(n_sim, start_idx, dtype=int)

        rng = np.random.default_rng(seed=42)

        # Vectorised simulation — eliminate inner loop over regimes
        # Precompute cumulative probability rows for inverse CDF sampling
        # cumsums shape: (n_reg, n_reg) — each row sums to 1.0
        cumsums = np.cumsum(P_arr, axis=1)   # cumulative row probabilities

        for t in range(horizon):
            paths[:, t] = states
            # Draw one uniform random per simulation — shape (n_sim,)
            rand = rng.random(n_sim)
            # For each sim, look up cumulative row for its current state
            # then find first column where cumsum > rand → next state
            # Vectorised via broadcasting: (n_sim, n_reg) comparison
            cum_for_state = cumsums[states]          # shape (n_sim, n_reg)
            new_states    = (rand[:, None] > cum_for_state).sum(axis=1).astype(int)
            new_states    = np.clip(new_states, 0, n_reg - 1)
            states        = new_states

        # Vectorised regime probability — one outer loop over n_reg (≤4 values)
        regime_probs = np.empty((n_reg, horizon))
        for s in range(n_reg):
            regime_probs[s] = (paths == s).mean(axis=0)

        regime_probs_df = pd.DataFrame(
            regime_probs,
            index   = regimes,
            columns = range(1, horizon + 1)
        )

        # Terminal probabilities (day = horizon)
        terminal = regime_probs_df.iloc[:, -1]

        # Most likely regime at each future day
        most_likely = regime_probs_df.idxmax(axis=0)

        # Expected time in each regime over horizon
        time_in_regime = regime_probs_df.sum(axis=1)  # sum over days

        return {
            "paths":            paths,             # (n_sim × horizon) int array
            "regime_probs":     regime_probs_df,   # prob of each regime per day
            "terminal_probs":   terminal,          # prob distribution at horizon end
            "most_likely":      most_likely,       # most likely regime per day
            "time_in_regime":   time_in_regime,    # expected days in each regime
            "current_regime":   current_regime,
            "horizon_days":     horizon,
            "n_simulations":    n_sim,
        }


# ============================================================
#  PROBABILISTIC ALLOCATOR
# ============================================================

class ProbabilisticAllocator:
    """
    Blends regime-specific strategy allocations using the MC regime
    probability distribution rather than a hard regime switch.

    Hard switch (current approach):
        Regime = MEAN_REVERTING → MR strategies get capital, momentum gets 0

    Probabilistic blend:
        P(MEAN_REVERTING) = 0.60, P(HIGH_VOL) = 0.30, P(TRENDING) = 0.10
        → Allocation = 0.60 × MR_alloc + 0.30 × HV_alloc + 0.10 × TR_alloc

    This is more conservative and robust when the regime is ambiguous —
    it avoids cliff-edge reallocations from small changes in regime probability.

    The blend can be for the current day (using current probabilities)
    or for a future horizon (using the terminal probability distribution).
    """

    def __init__(self, params: MarkovRegimeParams):
        self.p = params

    def blend(
        self,
        regime_probs:          pd.Series,          # probability per regime
        regime_allocations:    dict,                # {regime: {strategy: weight}}
        strategy_names:        list,
    ) -> dict:
        """
        Parameters
        ----------
        regime_probs       : probability of each regime (sums to 1)
        regime_allocations : for each regime, the allocation dict
        strategy_names     : list of all strategy names

        Returns
        -------
        dict of {strategy: blended_weight}
        """
        p = self.p

        blended = {s: 0.0 for s in strategy_names}

        for regime, prob in regime_probs.items():
            if prob < p.min_regime_prob:
                continue
            if regime not in regime_allocations:
                continue
            alloc = regime_allocations[regime]
            for strategy in strategy_names:
                blended[strategy] += prob * alloc.get(strategy, 0.0)

        # Re-normalise
        total = sum(blended.values())
        if total > 0:
            blended = {s: v / total for s, v in blended.items()}

        return blended

    def forward_blend(
        self,
        sim_result:            dict,
        regime_allocations:    dict,
        strategy_names:        list,
        horizon_day:           int = -1,    # -1 = terminal distribution
    ) -> dict:
        """
        Blends allocations for a specific future day's regime probability.
        horizon_day = -1 uses the terminal (end-of-horizon) distribution.
        """
        probs = sim_result["regime_probs"]
        if horizon_day == -1:
            prob_series = probs.iloc[:, -1]
        else:
            col = min(horizon_day, probs.shape[1])
            prob_series = probs.iloc[:, col - 1]

        return self.blend(prob_series, regime_allocations, strategy_names)


# ============================================================
#  MARKOV REGIME MODEL — MAIN CLASS
# ============================================================

class MarkovRegimeModel:
    """
    Full Markov Chain Monte Carlo regime model.

    Integrates with the existing portfolio_orchestrator.py by:
    1. Building a historical regime sequence from price data
    2. Estimating the transition probability matrix
    3. Simulating future regime paths via Monte Carlo
    4. Producing blended strategy allocations weighted by regime probabilities
    5. Reporting regime transition risk and steady-state forecasts

    Usage
    -----
    model  = MarkovRegimeModel(prices, params)
    result = model.run(current_regime="MEAN_REVERTING")

    # Use blended allocations instead of hard-switch
    allocs = result["blended_allocations"]

    # Check where we're likely to be in 63 days
    terminal = result["terminal_probs"]
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        params: Optional[MarkovRegimeParams] = None,
    ):
        self.prices    = prices
        self.params    = params or MarkovRegimeParams()
        self.seq_builder   = RegimeSequenceBuilder(self.params)
        self.estimator     = TransitionMatrixEstimator(self.params)
        self.simulator     = MarkovMonteCarloSimulator(self.params)
        self.allocator     = ProbabilisticAllocator(self.params)

    # ----------------------------------------------------------
    def run(
        self,
        current_regime:     str,
        regime_allocations: Optional[dict] = None,
        strategy_names:     Optional[list] = None,
    ) -> dict:
        """
        Full pipeline.

        Parameters
        ----------
        current_regime     : string label from RegimeDetector
        regime_allocations : {regime: {strategy: weight}} for blending
        strategy_names     : list of strategy names

        Returns
        -------
        Full result dict including transition matrix, MC simulation,
        blended allocations, steady-state, and sojourn times.
        """
        p = self.params

        # main.py passes MarketRegime.value ("mean_reverting", lower-case);
        # this chain's states are UPPER-case. Without normalising, the
        # simulation silently starts in (absorbing) UNKNOWN.
        current_regime = str(getattr(current_regime, "value", current_regime)).upper()

        if p.verbose:
            print(f"\n  [MarkovModel] Building regime sequence "
                  f"({len(self.prices)} days)...")

        # Step 1: Build historical regime sequence
        sequence = self.seq_builder.build_from_prices(self.prices)

        if p.verbose:
            vc = sequence.value_counts()
            print("  [MarkovModel] Observed regime distribution:")
            for reg, cnt in vc.items():
                pct = 100 * cnt / len(sequence)
                print(f"    {reg:<20}: {cnt:>5} days  ({pct:.1f}%)")

        # Step 2: Estimate transition matrix
        if p.verbose:
            print("  [MarkovModel] Estimating transition matrix...")

        P = self.estimator.estimate(sequence)

        # Step 3: Steady state
        steady_state  = self.estimator.steady_state(P)
        sojourn_times = self.estimator.mean_sojourn_times(P)

        if p.verbose:
            print("  [MarkovModel] Steady-state distribution:")
            for reg in p.regimes:
                print(f"    {reg:<20}: {steady_state[reg]:.3f}  "
                      f"(avg {sojourn_times[reg]:.1f}d per visit)")

        # Step 4: Monte Carlo simulation
        if p.verbose:
            print(f"  [MarkovModel] Running {p.n_simulations:,} simulations "
                  f"over {p.horizon_days}d horizon from {current_regime}...")

        sim = self.simulator.simulate(P, current_regime)

        if p.verbose:
            print("  [MarkovModel] Terminal regime probabilities "
                  f"(day {p.horizon_days}):")
            for reg, prob in sim["terminal_probs"].sort_values(ascending=False).items():
                bar = "█" * int(prob * 30)
                print(f"    {reg:<20}: {prob:.3f}  {bar}")

        # Step 5: Blended allocations (if provided)
        blended_current  = {}
        blended_terminal = {}

        if regime_allocations and strategy_names:
            # Current-day blend using today's MC probabilities (day 1)
            blended_current = self.allocator.forward_blend(
                sim, regime_allocations, strategy_names, horizon_day=1
            )
            # Forward-looking blend using terminal distribution
            blended_terminal = self.allocator.forward_blend(
                sim, regime_allocations, strategy_names, horizon_day=-1
            )

            if p.verbose:
                print("\n  [MarkovModel] Blended allocations (current day):")
                for s, w in sorted(blended_current.items(), key=lambda x: -x[1]):
                    print(f"    {s:<25}: {w:.3f}")

        # Step 6: Transition risk metrics
        # How likely are we to change regime at least once in the horizon?
        paths       = sim["paths"]
        start_idx   = self.params.regimes.index(
            current_regime if current_regime in self.params.regimes else "UNKNOWN"
        )
        stays_same  = (paths == start_idx).all(axis=1).mean()
        transition_risk = 1.0 - stays_same

        # Most likely regime at each of next 5 / 10 / 21 / 63 days
        checkpoints = {}
        for day in [5, 10, 21, 63]:
            if day <= p.horizon_days:
                col = sim["regime_probs"].iloc[:, day - 1]
                checkpoints[f"day_{day}"] = {
                    "most_likely":   col.idxmax(),
                    "probability":   round(float(col.max()), 4),
                    "distribution":  col.round(4).to_dict(),
                }

        return {
            # Core outputs
            "transition_matrix":   P,
            "steady_state":        steady_state,
            "sojourn_times":       sojourn_times,
            "simulation":          sim,

            # Forward-looking
            "current_regime":      current_regime,
            "terminal_probs":      sim["terminal_probs"],
            "most_likely_path":    sim["most_likely"],
            "time_in_regime":      sim["time_in_regime"],
            "checkpoints":         checkpoints,
            "transition_risk":     round(transition_risk, 4),

            # Blended allocations
            "blended_allocations":          blended_current,
            "blended_allocations_terminal": blended_terminal,

            # Regime sequence used for fitting
            "regime_sequence":     sequence,
        }
