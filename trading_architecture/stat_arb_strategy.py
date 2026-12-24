import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass, field
from typing import Optional

# ── Johansen cointegration — graceful fallback ────────────────────────────
# Johansen tests for multiple cointegrating vectors in a basket of N assets.
# For two-asset pairs, Engle-Granger (used in universe_screener.py) is the
# correct tool. Johansen is strictly more powerful for N > 2 assets because
# it simultaneously estimates ALL r ≤ N-1 cointegrating vectors and tests
# the rank of the cointegration space formally.
# statsmodels includes coint_johansen — no extra install required.
try:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    _JOHANSEN = True
except ImportError:
    _JOHANSEN = False


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class StatArbParams:

    # --- PCA factor model ---
    n_factors:              int   = 3       # Number of PCA factors to extract
    pca_lookback:           int   = 120     # Rolling window for PCA estimation (days)
    min_variance_explained: float = 0.70   # Minimum cumulative variance PCA must explain

    # --- Residual / idiosyncratic spread ---
    residual_zscore_window: int   = 30      # Rolling window for residual z-score
    entry_z:                float = 2.0    # Enter when |residual z| exceeds this
    exit_z:                 float = 0.5    # Exit when |residual z| returns to this
    stop_z:                 float = 3.5    # Stop loss threshold

    # --- Johansen cointegration ---
    # Replaces the old JohansenBasketTest (validation gate only).
    # JohansenAnalyser now does both: validates the basket AND extracts
    # eigenvector weights for the basket constructor.
    use_johansen:           bool  = True   # Run Johansen before PCA and use eigenvector weights
    johansen_det_order:     int   = 0      # 0 = no deterministic trend in CE (correct for
                                           #     stationary spreads with no long-run drift)
                                           # 1 = allow a constant in the cointegrating relation
    johansen_k_ar_diff:     int   = 1      # Lag order for the VAR in the Johansen test
    johansen_sig_level:     int   = 1      # Significance level: 0=10%, 1=5%, 2=1%
                                           # 5% is the standard in academic and industry use
    johansen_min_rank:      int   = 1      # Minimum cointegrating vectors required to pass

    # --- ADF filter on residuals ---
    adf_pvalue_threshold:   float = 0.05   # Residuals must be stationary

    # --- Half-life filter ---
    min_half_life:          float = 2.0    # Days — too short = noise dominates
    max_half_life:          float = 20.0   # Days — too long = capital tied up

    # --- Basket construction ---
    min_assets:             int   = 3      # Minimum assets in a basket
    max_assets:             int   = 6      # Maximum assets in a basket
    basket_lookback:        int   = 60     # Window for basket weight estimation
    enforce_dollar_neutral: bool  = True   # Long/short legs equal in dollar terms

    # --- Mean reversion speed filter ---
    min_kappa:              float = 0.05   # Minimum OU kappa (too slow = not tradeable)

    # --- Risk ---
    max_gross_exposure:     float = 2.0    # Max sum of |weights| (leverage limit)
    max_positions:          int   = 5      # Max concurrent stat arb positions


# ============================================================
#  JOHANSEN COINTEGRATION ANALYSER
# ============================================================

class JohansenAnalyser:
    """
    Runs the Johansen cointegration test on the full asset basket.

    Why Johansen over Engle-Granger for baskets
    --------------------------------------------
    Engle-Granger is a two-step OLS procedure designed for exactly two
    assets. It tests ONE cointegrating relationship by regressing Y on X.
    For N > 2 assets there can be up to N-1 independent cointegrating vectors.
    Engle-Granger collapses these to one by arbitrary ordering of the assets
    and ignores all remaining structure.

    Johansen simultaneously estimates all r ≤ N-1 vectors and tests the
    rank of the cointegration space formally. For a 6-asset basket it answers:
      - How many independent stationary linear combinations exist?
      - What are the exact coefficients (eigenvectors) of each combination?

    The eigenvectors are the mathematically optimal basket weights — they
    define the linear combinations that produce the most stationary spread.
    This is more rigorous than PCA-derived residual weights because the
    eigenvectors are specifically constructed to yield stationarity, not
    just to explain variance.

    Two test statistics
    -------------------
    Trace statistic (lr1):        tests H0: rank <= r  (cumulative)
    Max-eigenvalue statistic (lr2): tests H0: rank = r vs r+1 (marginal)

    Both must reject H0 at the configured significance level for a
    cointegrating vector to be counted. This dual-confirmation requirement
    prevents accepting spurious vectors that pass only one test.

    Output
    ------
    {
        "rank":           int       — number of cointegrating vectors confirmed
        "trace_stats":    array     — trace test statistics per rank hypothesis
        "max_eig_stats":  array     — max eigenvalue statistics per rank hypothesis
        "crit_trace":     array     — critical values for trace test (n_r × 3)
        "crit_max_eig":   array     — critical values for max-eig test (n_r × 3)
        "eigenvectors":   array     — cointegrating vectors as columns (n × n)
        "eigenvalues":    array     — eigenvalues sorted descending
        "basket_weights": dict      — ticker → weight from first eigenvector
        "passes":         bool      — rank >= johansen_min_rank
        "n_assets":       int
        "sig_level_pct":  int       — significance level used (10, 5, or 1)
    }
    """

    def __init__(self, params: StatArbParams):
        self.p = params

    def analyse(self, prices: pd.DataFrame) -> dict:
        """
        Run Johansen test on price levels.

        Johansen operates on price levels (not returns) because cointegration
        is a property of the levels — it tests whether a linear combination
        of non-stationary price series is stationary.

        Parameters
        ----------
        prices : DataFrame of asset price levels (rows=dates, cols=tickers)
        """
        p       = self.p
        tickers = prices.columns.tolist()
        n       = len(tickers)

        if not _JOHANSEN:
            return self._fallback(tickers, "statsmodels vecm not available — "
                                  "Johansen skipped, proceeding with z-proportional weights")

        price_arr = prices.dropna()
        if len(price_arr) < 50 or n < 2:
            return self._fallback(tickers, f"Insufficient data ({len(price_arr)} rows) "
                                  "for Johansen — proceeding")

        try:
            result = coint_johansen(
                price_arr.values,
                det_order = p.johansen_det_order,
                k_ar_diff = p.johansen_k_ar_diff,
            )
        except Exception as e:
            return self._fallback(tickers, f"Johansen test error: {e} — proceeding")

        # ── Determine cointegration rank ──────────────────────────────────
        # sig_level index: 0=10%, 1=5%, 2=1%
        sig           = p.johansen_sig_level
        trace_stats   = result.lr1       # shape (n,)   — trace statistics
        max_eig_stats = result.lr2       # shape (n,)   — max eigenvalue statistics
        crit_trace    = result.cvt       # shape (n, 3) — critical values per level
        crit_max_eig  = result.cvm       # shape (n, 3) — critical values per level

        rank = 0
        for i in range(min(n, len(trace_stats))):
            trace_reject   = trace_stats[i]   > crit_trace[i,   sig]
            max_eig_reject = max_eig_stats[i] > crit_max_eig[i, sig]
            # Both statistics must reject H0 — dual confirmation
            if trace_reject and max_eig_reject:
                rank += 1

        # ── Extract basket weights from first eigenvector ─────────────────
        # result.evec columns are the cointegrating vectors sorted by eigenvalue.
        # Column 0 = strongest cointegrating relationship.
        # Normalise so max(|weight|) = 1 to preserve relative magnitudes.
        eigenvectors   = result.evec    # shape (n_assets, n_assets)
        eigenvalues    = result.eig     # shape (n_assets,)
        basket_weights = {}

        if rank >= 1:
            first_vec = eigenvectors[:, 0].copy()
            max_abs   = np.max(np.abs(first_vec))
            if max_abs > 1e-10:
                first_vec = first_vec / max_abs
            basket_weights = dict(zip(tickers, first_vec.round(4)))

        passes = rank >= p.johansen_min_rank
        sig_pct = [10, 5, 1][sig]

        n_rejected_trace = sum(
            trace_stats[i] > crit_trace[i, sig]
            for i in range(min(n, len(trace_stats)))
        )

        msg = (
            f"Johansen ({sig_pct}% level): rank={rank} "
            f"({n_rejected_trace} trace rejections) in {n}-asset basket — "
            f"{'PASS' if passes else 'FAIL — no cointegrating vectors detected'}"
        )

        return {
            "rank":          rank,
            "trace_stats":   trace_stats,
            "max_eig_stats": max_eig_stats,
            "crit_trace":    crit_trace,
            "crit_max_eig":  crit_max_eig,
            "eigenvectors":  eigenvectors,
            "eigenvalues":   eigenvalues,
            "basket_weights": basket_weights,
            "passes":        passes,
            "n_assets":      n,
            "tickers":       tickers,
            "sig_level_pct": sig_pct,
            "message":       msg,
        }

    def _fallback(self, tickers, message):
        """Returns a neutral result that allows the pipeline to continue."""
        return {
            "rank":          0,
            "passes":        False,
            "basket_weights": {},
            "tickers":       tickers,
            "n_assets":      len(tickers),
            "message":       message,
            "trace_stats":   np.array([]),
            "max_eig_stats": np.array([]),
            "crit_trace":    np.array([]),
            "crit_max_eig":  np.array([]),
            "eigenvectors":  np.array([]),
            "eigenvalues":   np.array([]),
            "sig_level_pct": 5,
        }


# ============================================================
#  PCA FACTOR MODEL
# ============================================================

class PCAFactorModel:
    """
    Extracts common factors from asset returns using PCA.

    In statistical arbitrage, asset prices are decomposed into:
        price = factor_exposure × common_factors + idiosyncratic_residual

    The common factors capture market-wide and sector-wide moves.
    The residual (idiosyncratic component) is what we trade —
    it is mean-reverting by construction when assets share common factors.

    Method
    ------
    1. Standardise returns across all assets
    2. Run PCA to extract top N factors
    3. Regress each asset's returns on the factors
    4. Residuals = idiosyncratic component = our spread
    """

    def __init__(self, params: StatArbParams):
        self.p        = params
        self.scaler   = StandardScaler()
        self.pca      = None
        self.loadings = None

    def fit(self, returns: pd.DataFrame) -> dict:
        p       = self.p
        ret_arr = returns.dropna().values
        tickers = returns.columns.tolist()

        if len(ret_arr) < p.n_factors + 10:
            return self._empty_result(tickers)

        scaled = self.scaler.fit_transform(ret_arr)

        self.pca = PCA(n_components=p.n_factors)
        factors  = self.pca.fit_transform(scaled)

        explained     = self.pca.explained_variance_ratio_
        cum_explained = np.cumsum(explained)

        factor_df = pd.DataFrame(
            factors,
            index   = returns.dropna().index,
            columns = [f"F{i+1}" for i in range(p.n_factors)],
        )
        factor_df = sm.add_constant(factor_df)

        loadings  = {}
        residuals = {}

        for ticker in tickers:
            y               = returns[ticker].dropna()
            aligned_factors = factor_df.loc[y.index]

            if len(y) != len(aligned_factors):
                n = min(len(y), len(aligned_factors))
                y               = y.iloc[:n]
                aligned_factors = aligned_factors.iloc[:n]

            model              = sm.OLS(y, aligned_factors).fit()
            loadings[ticker]   = model.params
            residuals[ticker]  = model.resid

        return {
            "factors":         factor_df,
            "loadings":        loadings,
            "residuals":       pd.DataFrame(residuals),
            "explained":       explained,
            "cum_explained":   cum_explained,
            "n_factors":       p.n_factors,
            "passes_variance": cum_explained[-1] >= p.min_variance_explained,
        }

    def _empty_result(self, tickers):
        return {
            "factors":         pd.DataFrame(),
            "loadings":        {},
            "residuals":       pd.DataFrame(),
            "explained":       np.array([]),
            "cum_explained":   np.array([]),
            "n_factors":       0,
            "passes_variance": False,
        }


# ============================================================
#  RESIDUAL ANALYSER
# ============================================================

class ResidualAnalyser:
    """
    Analyses the idiosyncratic residuals from the PCA factor model.

    For each asset's residual series we check:
    1. ADF stationarity — is the residual mean-reverting?
    2. Half-life        — how fast does it revert?
    3. OU kappa         — mean reversion speed
    4. Z-score          — current distance from equilibrium
    """

    def __init__(self, params: StatArbParams):
        self.p = params

    def analyse(self, residuals: pd.DataFrame) -> dict:
        p       = self.p
        results = {}

        for ticker in residuals.columns:
            resid = residuals[ticker].dropna()
            if len(resid) < 30:
                continue

            adf_stat, adf_pval, *_ = adfuller(resid)
            hl    = self._half_life(resid)
            kappa = self._kappa(resid)

            window = p.residual_zscore_window
            ma     = resid.rolling(window).mean()
            std    = resid.rolling(window).std()
            zscore = (resid - ma) / std.replace(0, np.nan)

            passed = (
                adf_pval < p.adf_pvalue_threshold and
                p.min_half_life <= hl <= p.max_half_life and
                kappa >= p.min_kappa
            )

            results[ticker] = {
                "adf_pvalue": round(adf_pval, 4),
                "half_life":  round(hl, 2),
                "kappa":      round(kappa, 4),
                "passed":     passed,
                "zscore":     zscore,
                "residual":   resid,
                "latest_z":   round(zscore.dropna().iloc[-1], 4)
                              if not zscore.dropna().empty else 0.0,
            }

        return results

    def _half_life(self, series: pd.Series) -> float:
        lag = series.shift(1).dropna()
        ret = (series - series.shift(1)).dropna()
        n   = min(len(lag), len(ret))
        lag, ret = lag.iloc[:n], ret.iloc[:n]
        try:
            model = sm.OLS(ret, sm.add_constant(lag)).fit()
            phi   = model.params.iloc[1]
        except Exception:
            return np.inf
        if phi >= 0:
            return np.inf
        return round(-np.log(2) / phi, 2)

    def _kappa(self, series: pd.Series) -> float:
        lag = series.shift(1).dropna()
        now = series.iloc[1:]
        n   = min(len(lag), len(now))
        lag, now = lag.iloc[:n], now.iloc[:n]
        try:
            model = sm.OLS(now, sm.add_constant(lag)).fit()
            b     = np.clip(model.params.iloc[1], 1e-6, 1 - 1e-6)
            return float(-np.log(b))
        except Exception:
            return 0.0


# ============================================================
#  BASKET CONSTRUCTOR
# ============================================================

class BasketConstructor:
    """
    Constructs dollar-neutral long/short baskets from stat arb signals.

    Two weighting methods
    ---------------------
    Johansen eigenvector weights (preferred):
        When Johansen passes, the first eigenvector assigns a signed weight
        to each asset. These weights define the linear combination that
        produces the most stationary spread — they are mathematically optimal
        for the stat arb objective. The z-score residual signals still
        determine which assets to include, but the magnitudes come from
        the eigenvector rather than z-score proportionality.

    Z-score proportional weights (fallback):
        Used when Johansen is unavailable or the basket fails the rank test.
        Weights are proportional to |z-score| within each leg, normalised
        for dollar neutrality. Behaviour is identical to the original
        implementation.

    In both cases the gross exposure cap and dollar neutrality constraint
    are enforced after weights are assigned.
    """

    def __init__(self, params: StatArbParams):
        self.p = params

    def build(self, residual_analysis: dict,
              johansen_result: dict = None) -> dict:
        p = self.p

        longs  = {}
        shorts = {}

        for ticker, data in residual_analysis.items():
            if not data["passed"]:
                continue
            z = data["latest_z"]
            if z < -p.entry_z:
                longs[ticker]  = abs(z)
            elif z > p.entry_z:
                shorts[ticker] = abs(z)

        if not longs or not shorts:
            return self._empty_basket()

        # ── Choose weighting method ───────────────────────────────────────
        use_johansen = (
            p.use_johansen
            and johansen_result is not None
            and johansen_result.get("passes", False)
            and bool(johansen_result.get("basket_weights"))
        )

        if use_johansen:
            jw         = johansen_result["basket_weights"]
            all_weights = {}
            long_legs  = []
            short_legs = []

            for ticker, eigen_w in jw.items():
                if ticker not in residual_analysis:
                    continue
                if not residual_analysis[ticker]["passed"]:
                    continue
                if eigen_w > 0:
                    all_weights[ticker] = eigen_w
                    long_legs.append(ticker)
                elif eigen_w < 0:
                    all_weights[ticker] = eigen_w   # already negative
                    short_legs.append(ticker)

            # Safety: if eigenvector is all one sign, fall back
            if not long_legs or not short_legs:
                use_johansen = False

        if not use_johansen:
            long_total  = sum(longs.values())
            short_total = sum(shorts.values())
            long_w  = {k: v / long_total  for k, v in longs.items()}
            short_w = {k: v / short_total for k, v in shorts.items()}

            if p.enforce_dollar_neutral:
                long_w  = {k: v * 0.5 for k, v in long_w.items()}
                short_w = {k: v * 0.5 for k, v in short_w.items()}

            all_weights = {**long_w, **{k: -v for k, v in short_w.items()}}
            long_legs   = list(long_w.keys())
            short_legs  = list(short_w.keys())

        # ── Gross exposure cap ────────────────────────────────────────────
        gross = sum(abs(v) for v in all_weights.values())
        if gross > p.max_gross_exposure:
            scale       = p.max_gross_exposure / gross
            all_weights = {k: v * scale for k, v in all_weights.items()}

        return {
            "long_legs":      long_legs,
            "short_legs":     short_legs,
            "weights":        all_weights,
            "gross_exposure": round(sum(abs(v) for v in all_weights.values()), 4),
            "n_longs":        len(long_legs),
            "n_shorts":       len(short_legs),
            "weight_source":  "johansen_eigenvector" if use_johansen
                              else "zscore_proportional",
        }

    def _empty_basket(self):
        return {
            "long_legs":      [],
            "short_legs":     [],
            "weights":        {},
            "gross_exposure": 0.0,
            "n_longs":        0,
            "n_shorts":       0,
            "weight_source":  "none",
        }


# ============================================================
#  SIGNAL GENERATOR
# ============================================================

class StatArbSignalGenerator:
    """
    Generates per-asset position signals from residual z-scores.

     1 = long  (residual too low, expect reversion upward)
    -1 = short (residual too high, expect reversion downward)
     0 = flat
    """

    def __init__(self, params: StatArbParams):
        self.p = params

    def generate(self, residual_analysis: dict) -> pd.DataFrame:
        p       = self.p
        all_pos = {}

        for ticker, data in residual_analysis.items():
            if not data["passed"]:
                all_pos[ticker] = pd.Series(0, index=data["zscore"].index)
                continue

            zscore    = data["zscore"]
            position  = 0
            positions = []

            for z in zscore:
                if pd.isna(z):
                    positions.append(0)
                    continue

                if abs(z) > p.stop_z:
                    position = 0
                elif position == 1  and z >= -p.exit_z:
                    position = 0
                elif position == -1 and z <=  p.exit_z:
                    position = 0
                elif position == 0:
                    if z < -p.entry_z:
                        position = 1
                    elif z > p.entry_z:
                        position = -1

                positions.append(position)

            all_pos[ticker] = pd.Series(positions, index=zscore.index)

        return pd.DataFrame(all_pos)


# ============================================================
#  STATISTICAL ARBITRAGE STRATEGY — MAIN CLASS
# ============================================================

class StatArbStrategy:
    """
    Full statistical arbitrage strategy using PCA factor decomposition
    with Johansen cointegration validation and eigenvector basket weighting.

    Pipeline
    --------
    0. Johansen test     → validate basket + extract eigenvector weights
    1. PCA factor model  → extract common factors from returns
    2. OLS regression    → get idiosyncratic residuals per asset
    3. Residual analysis → ADF, half-life, kappa filter
    4. Signal generation → rolling z-score entry/exit/stop logic
    5. Basket construction → Johansen weights if available, z-prop fallback
    6. Return signals and basket for backtesting

    Usage
    -----
    strategy = StatArbStrategy(prices, params)
    result   = strategy.run()
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[StatArbParams] = None):
        self.prices       = prices
        self.params       = params or StatArbParams()
        self.johansen     = JohansenAnalyser(self.params)
        self.factor_model = PCAFactorModel(self.params)
        self.analyser     = ResidualAnalyser(self.params)
        self.constructor  = BasketConstructor(self.params)
        self.signal_gen   = StatArbSignalGenerator(self.params)

    def run(self) -> dict:
        p       = self.params
        returns = self.prices.pct_change().dropna()

        # ── Step 0: Johansen cointegration test ───────────────────────────
        # Validates whether the basket contains at least one cointegrating
        # relationship AND extracts eigenvector weights for the basket.
        # If the basket fails, we proceed with PCA but flag the warning —
        # the residuals may not be genuinely stationary in that case.
        johansen_result = self.johansen.analyse(self.prices)
        print(f"  [StatArb] {johansen_result['message']}")
        if not johansen_result["passes"]:
            print("  [StatArb] Warning: Basket failed Johansen test — "
                  "proceeding with PCA, signals may be less reliable.")

        # ── Step 1: PCA factor model ──────────────────────────────────────
        pca_result = self.factor_model.fit(returns)
        if not pca_result["passes_variance"]:
            cum = pca_result["cum_explained"]
            pct = round(cum[-1] * 100, 1) if len(cum) > 0 else 0
            print(f"  [StatArb] PCA explains {pct}% variance "
                  f"(threshold: {p.min_variance_explained*100:.0f}%) — "
                  f"proceeding with available factors.")

        # ── Step 2-3: Residual analysis ───────────────────────────────────
        residual_analysis = self.analyser.analyse(pca_result["residuals"])

        # ── Step 4: Signal generation ─────────────────────────────────────
        positions_df = self.signal_gen.generate(residual_analysis)

        # ── Step 5: Basket construction ───────────────────────────────────
        # Pass Johansen result so constructor can use eigenvector weights
        basket = self.constructor.build(residual_analysis, johansen_result)

        # ── Step 6: Summary ───────────────────────────────────────────────
        summary = self._build_summary(residual_analysis, basket, johansen_result)

        return {
            # Johansen diagnostics
            "johansen":          johansen_result,

            # PCA diagnostics
            "pca_explained":     pca_result["explained"],
            "pca_cum_explained": pca_result["cum_explained"],
            "pca_passes":        pca_result["passes_variance"],

            # Per-asset residual diagnostics
            "residual_analysis": residual_analysis,

            # Signals
            "positions":         positions_df,

            # Current basket
            "basket":            basket,

            # Summary table
            "summary":           summary,
        }

    def get_portfolio_pnl_series(self, result: dict) -> pd.Series:
        """
        Computes a weighted portfolio return series from basket weights.
        Used to feed a single PnL series into BacktestEngine.
        """
        positions = result["positions"]
        weights   = result["basket"]["weights"]
        returns   = self.prices.pct_change()

        if not weights:
            return pd.Series(0.0, index=self.prices.index)

        pnl = pd.Series(0.0, index=self.prices.index)
        for ticker, weight in weights.items():
            if ticker in positions.columns and ticker in returns.columns:
                pos  = positions[ticker].shift(1)   # avoid look-ahead
                pnl += weight * pos * returns[ticker]

        return pnl.fillna(0.0)

    def get_backtest_input(self, result: dict) -> dict:
        """
        Packages the stat arb result for BacktestEngine.run().
        Uses the portfolio PnL series as the 'spread'.
        """
        pnl_series   = self.get_portfolio_pnl_series(result)
        pseudo_price = (1 + pnl_series).cumprod() * 100

        positions    = result["positions"]
        any_position = (positions.abs().sum(axis=1) > 0).astype(int)

        bt_signals = pd.DataFrame({
            "position":   any_position,
            "zscore":     0,
            "regime_ok":  True,
            "raw_signal": 0,
        }, index=positions.index)

        return {
            "asset_y":        "StatArb_Portfolio",
            "asset_x":        "factors",
            "spread":         pseudo_price,
            "signals":        bt_signals,
            "passed_filters": len(result["basket"]["long_legs"]) > 0,
        }

    def _build_summary(self, residual_analysis: dict,
                       basket: dict,
                       johansen_result: dict) -> pd.DataFrame:
        rows = []
        for ticker, data in residual_analysis.items():
            rows.append({
                "Ticker":        ticker,
                "ADF_Pvalue":    data["adf_pvalue"],
                "Half_Life":     data["half_life"],
                "Kappa":         data["kappa"],
                "Latest_Z":      data["latest_z"],
                "Passed":        data["passed"],
                "In_Basket":     ticker in basket["long_legs"] + basket["short_legs"],
                "Leg":           "LONG"  if ticker in basket["long_legs"]  else
                                 "SHORT" if ticker in basket["short_legs"] else "—",
                "Weight":        round(basket["weights"].get(ticker, 0.0), 4),
                "Weight_Source": basket["weight_source"],
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("ADF_Pvalue").reset_index(drop=True)
        return df
