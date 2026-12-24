import pandas as pd
import numpy as np
import itertools
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.stattools import adfuller, coint
try:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    _JOHANSEN = True
except Exception:
    _JOHANSEN = False
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from dataclasses import dataclass, field
from typing import Optional

# ── Ledoit-Wolf covariance shrinkage — graceful fallback ──────────────────
# At 50+ tickers the raw correlation matrix has more parameters than
# observations. Ledoit-Wolf shrinks extreme eigenvalues toward the average,
# suppressing noise-driven correlations that would otherwise send spurious
# pairs to the cointegration screener.
# Included in scikit-learn — no extra install required.
try:
    from sklearn.covariance import LedoitWolf as _LedoitWolf
    _LEDOIT_WOLF = True
except ImportError:
    _LEDOIT_WOLF = False


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class UniverseScreenerParams:

    # --- Cointegration ---
    coint_pvalue_threshold:  float = 0.05   # Engle-Granger p-value cutoff
    coint_pvalue_loose:      float = 0.10   # Looser threshold for "watchlist"

    # Johansen confirmation: a second, more powerful cointegration test run
    # ONLY on pairs that already passed Engle-Granger + half-life + Hurst. A
    # pair that E-G accepts but Johansen rejects is downgraded PASS→WATCHLIST,
    # cutting false positives at scale. Cost is negligible (runs on few pairs);
    # no effect when nothing passes E-G (e.g. small/low-quality universes).
    use_johansen_confirm:    bool  = True
    johansen_sig_level:      int   = 1      # 0=90%, 1=95%, 2=99%

    # --- Half-life ---
    min_half_life:           float = 5.0    # Minimum days — faster than this = noise
    max_half_life:           float = 40.0   # Maximum days — slower = capital too tied up

    # --- Hurst exponent ---
    hurst_mr_threshold:      float = 0.45   # Below this = mean reverting
    hurst_consistency_pct:   float = 0.60   # Must be MR in this % of rolling windows

    # --- Correlation clustering ---
    cluster_corr_threshold:  float = 0.70   # Min correlation to be in same cluster
    min_cluster_size:        int   = 2      # Ignore singleton clusters

    # Scale the clustering cut with universe size. At <=20 tickers this is a
    # no-op (uses cluster_corr_threshold exactly). Above that, the threshold
    # tightens slightly with log(n) so a bigger universe doesn't collapse into
    # one giant cluster of spuriously-moderate correlations.
    cluster_threshold_dynamic: bool  = True
    cluster_threshold_cap:     float = 0.90  # never tighten past this

    # --- Cointegration pre-filter (scaling) ---
    # The Engle-Granger test (OLS + ADF) is O(C(n,2)) and dominates screener
    # cost as the universe grows. Cointegrated price series share a common
    # stochastic trend, so they are correlated in returns — pairs below this
    # returns-correlation floor are almost never cointegrated and are skipped
    # BEFORE the expensive test. Conservative by default so genuine pairs are
    # not lost. Only applied for large universes (see run()); small universes
    # still test every pair, so behaviour there is unchanged.
    coint_corr_prefilter:    float = 0.30
    prefilter_min_pairs:     int   = 100    # only pre-filter above this many pairs

    # --- Cointegration scan parallelism (scaling) ---
    # ProcessPoolExecutor gives true multi-core scaling for the CPU-bound,
    # GIL-holding statsmodels work. Auto-falls back to serial. Small scans run
    # serially (spawn overhead not worth it) so small-universe output is
    # unchanged and deterministic either way.
    screen_n_jobs:           int   = -1     # -1 = all cores, 1 = serial
    screen_max_workers:      int   = 8      # cap (each spawn re-imports statsmodels)
    screen_parallel_min:     int   = 64     # only parallelise above this many pairs

    # --- Liquidity (requires volume data if available) ---
    min_price:               float = 5.0    # Ignore penny stocks

    # --- Rolling window for stability checks ---
    stability_window:        int   = 126    # 6-month rolling window for Hurst
    stability_min_windows:   int   = 4      # Minimum windows needed for consistency

    # --- Ledoit-Wolf covariance shrinkage ---
    # Automatically enabled when universe exceeds 20 tickers.
    # Forces enable/disable with True/False. None = auto.
    use_ledoit_wolf:         object = None  # None=auto, True=always, False=never

    # --- Output ---
    top_n_pairs:             int   = 20     # Return top N pairs per strategy
    verbose:                 bool  = True


# ============================================================
#  CORRELATION CLUSTERER
# ============================================================

class CorrelationClusterer:
    """
    Groups assets by return correlation using hierarchical clustering.

    Why this matters
    ----------------
    Pairs trading only works between assets that share a common
    economic driver. Clustering finds those groups automatically —
    you don't need to know in advance that XOM and CVX are driven
    by crude oil. The correlation structure tells you.

    Method
    ------
    1. Compute full pairwise return correlation matrix
    2. Convert to distance matrix: d = 1 - |corr|
    3. Hierarchical clustering (Ward linkage)
    4. Cut dendrogram at threshold to form clusters
    5. Return cluster assignments and within-cluster correlation heatmap
    """

    def __init__(self, params: UniverseScreenerParams):
        self.p = params

    def _effective_cluster_threshold(self, n_assets: int) -> float:
        """
        Correlation cut for hierarchical clustering, optionally scaled with
        universe size. <=20 tickers → exactly cluster_corr_threshold (no change
        to existing behaviour). Larger universes tighten by ~0.05 per doubling
        of n beyond 20, capped at cluster_threshold_cap, so the dendrogram cut
        stays meaningful instead of merging everything.
        """
        base = self.p.cluster_corr_threshold
        if not self.p.cluster_threshold_dynamic or n_assets <= 20:
            return base
        bump = 0.05 * np.log2(n_assets / 20.0)
        return float(min(self.p.cluster_threshold_cap, base + bump))

    def cluster(self, prices: pd.DataFrame) -> dict:
        returns  = prices.pct_change(fill_method=None).dropna()
        n_assets = len(prices.columns)

        # ── Covariance / correlation matrix ───────────────────────────────
        # For large universes (50+ tickers) the raw correlation matrix has
        # more parameters than observations and is dominated by noise.
        # Ledoit-Wolf shrinkage pulls extreme eigenvalues toward the average,
        # suppressing spurious correlations that would create false clusters.
        #
        # Activation logic:
        #   use_ledoit_wolf = None  → auto: enable when n_assets > 20
        #   use_ledoit_wolf = True  → always use Ledoit-Wolf
        #   use_ledoit_wolf = False → always use raw correlation
        p = self.p
        lw_flag = p.use_ledoit_wolf
        use_lw  = (
            _LEDOIT_WOLF and (
                (lw_flag is None and n_assets > 20) or
                (lw_flag is True)
            )
        )

        if use_lw:
            try:
                # Fit on standardised returns — LW estimates covariance in
                # return space, we convert to correlation for clustering.
                ret_arr  = returns.values
                lw       = _LedoitWolf().fit(ret_arr)
                cov_clean = lw.covariance_

                # Convert covariance to correlation matrix
                std_diag = np.sqrt(np.diag(cov_clean))
                corr_arr = cov_clean / np.outer(std_diag, std_diag)
                np.fill_diagonal(corr_arr, 1.0)
                corr_arr = np.clip(corr_arr, -1.0, 1.0)
                corr     = pd.DataFrame(
                    corr_arr,
                    index   = returns.columns,
                    columns = returns.columns,
                )
                if p.verbose:
                    shrinkage = round(float(lw.shrinkage_), 4)
                    print(f"  [Clusterer] Ledoit-Wolf shrinkage={shrinkage} "
                          f"on {n_assets}-asset universe")
            except Exception as e:
                if p.verbose:
                    print(f"  [Clusterer] Ledoit-Wolf failed ({e}) — using raw corr")
                corr = returns.corr()
        else:
            corr = returns.corr()

        # Distance matrix: 0 = identical, 1 = uncorrelated, 2 = perfectly inverse
        dist = 1 - corr.abs()
        np.fill_diagonal(dist.values, 0)
        dist = dist.clip(lower=0)

        # Hierarchical clustering
        condensed = squareform(dist.values, checks=False)
        condensed = np.clip(condensed, 0, None)
        Z         = linkage(condensed, method="ward")

        # Cut at threshold (optionally scaled with universe size)
        eff_corr   = self._effective_cluster_threshold(n_assets)
        threshold  = 1 - eff_corr
        labels     = fcluster(Z, threshold, criterion="distance")

        # Build cluster dict
        tickers  = prices.columns.tolist()
        clusters = {}
        for ticker, label in zip(tickers, labels):
            clusters.setdefault(int(label), []).append(ticker)

        # Filter out singletons
        clusters = {k: v for k, v in clusters.items()
                    if len(v) >= self.p.min_cluster_size}

        # Within-cluster correlation summary
        cluster_stats = {}
        for cid, members in clusters.items():
            sub_corr = corr.loc[members, members]
            mask     = ~np.eye(len(sub_corr), dtype=bool)
            avg_corr = float(sub_corr.values[mask].mean()) if mask.any() else 0.0
            cluster_stats[cid] = {
                "members":       members,
                "size":          len(members),
                "avg_corr":      round(avg_corr, 4),
                "pairs":         list(itertools.combinations(members, 2)),
            }

        return {
            "corr_matrix":   corr,
            "clusters":      cluster_stats,
            "labels":        dict(zip(tickers, labels)),
            "n_clusters":    len(clusters),
        }


# ============================================================
#  COINTEGRATION SCREENER  —  parallel worker plumbing
# ============================================================
# ProcessPoolExecutor pickles the worker + its args, so these must be
# module-level. The price frame is shipped to each worker ONCE via the pool
# initializer (not re-pickled per pair) and stashed in a process global.

_SCREEN_PRICES = None
_SCREEN_PARAMS = None


def _screen_pool_init(prices, params):
    global _SCREEN_PRICES, _SCREEN_PARAMS
    _SCREEN_PRICES = prices
    _SCREEN_PARAMS = params


def _screen_pair_worker(pair):
    y, x = pair
    screener = CointegrationScreener(_SCREEN_PARAMS)
    return screener._test_pair(_SCREEN_PRICES[y], _SCREEN_PRICES[x], y, x)


class CointegrationScreener:
    """
    Runs Engle-Granger cointegration test on all candidate pairs
    and ranks by p-value.

    Also computes:
    - OLS beta (hedge ratio)
    - Spread half-life via OU calibration
    - ADF on spread
    - Spread Hurst exponent
    - Rolling correlation stability
    """

    def __init__(self, params: UniverseScreenerParams):
        self.p = params

    def screen(
        self,
        prices:  pd.DataFrame,
        pairs:   Optional[list] = None,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        prices : price DataFrame
        pairs  : list of (y, x) tuples. If None, tests all combinations.
        """
        if pairs is None:
            tickers = prices.columns.tolist()
            pairs   = list(itertools.combinations(tickers, 2))

        valid = [(y, x) for y, x in pairs
                 if y in prices.columns and x in prices.columns]

        p = self.p
        use_pool = (p.screen_n_jobs != 1) and (len(valid) > p.screen_parallel_min)

        rows = None
        if use_pool:
            rows = self._screen_parallel(prices, valid)   # None on failure

        if rows is None:   # serial path (small scans, or pool unavailable)
            rows = [self._test_pair(prices[y], prices[x], y, x) for y, x in valid]

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        df = df.sort_values("Coint_Pvalue").reset_index(drop=True)
        return df

    def _screen_parallel(self, prices: pd.DataFrame, valid: list):
        """
        Run _test_pair across processes. Returns a list of row dicts, or None
        if the pool could not be used (caller falls back to serial). Output is
        order-independent (the caller sorts by p-value), so results are
        identical to the serial path.
        """
        import os
        from concurrent.futures import ProcessPoolExecutor
        p = self.p
        n_jobs = p.screen_n_jobs if p.screen_n_jobs > 0 else (os.cpu_count() or 1)
        n_workers = max(1, min(n_jobs, p.screen_max_workers, len(valid)))
        if n_workers <= 1:
            return None
        try:
            chunk = max(1, len(valid) // (n_workers * 4))
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_screen_pool_init,
                initargs=(prices, p),
            ) as ex:
                return list(ex.map(_screen_pair_worker, valid, chunksize=chunk))
        except Exception as e:
            if p.verbose:
                print(f"  [Screener] Parallel scan unavailable ({e}); running serial")
            return None

    def _test_pair(
        self, series_y: pd.Series, series_x: pd.Series, y: str, x: str
    ) -> dict:
        p = self.p

        # Align
        combined = pd.concat([series_y, series_x], axis=1).dropna()
        if len(combined) < 100:
            return self._empty_pair(y, x, "Insufficient data")

        sy = combined.iloc[:, 0]
        sx = combined.iloc[:, 1]

        # Cointegration test
        try:
            _, coint_pval, _ = coint(sy, sx)
        except Exception:
            coint_pval = 1.0

        # OLS hedge ratio
        try:
            from statsmodels.regression.linear_model import OLS
            import statsmodels.api as sm
            model = OLS(sy, sm.add_constant(sx)).fit()
            beta  = float(model.params.iloc[1])
        except Exception:
            beta = 1.0

        spread = sy - beta * sx

        # ADF on spread
        try:
            adf_pval = float(adfuller(spread.dropna())[1])
        except Exception:
            adf_pval = 1.0

        # Half-life
        hl = self._half_life(spread)

        # Hurst exponent
        hurst = self._hurst(spread)

        # Rolling Hurst consistency
        hurst_consistency = self._hurst_consistency(spread)

        # Correlation
        corr = float(sy.corr(sx))

        # Rolling correlation stability (std of rolling 60d corr)
        roll_corr     = sy.rolling(60).corr(sx).dropna()
        corr_stability = float(roll_corr.std()) if len(roll_corr) > 0 else 1.0

        # Pass/fail
        passes = (
            coint_pval <= p.coint_pvalue_threshold and
            p.min_half_life <= hl <= p.max_half_life and
            hurst < p.hurst_mr_threshold
        )

        # Johansen confirmation gate (only on E-G passers — see param docs).
        johansen_ok = True
        if passes and p.use_johansen_confirm and _JOHANSEN:
            johansen_ok = self._johansen_confirms(sy, sx)
            if not johansen_ok:
                passes = False   # E-G accepted but Johansen rejected → downgrade

        watchlist = (
            not passes and
            coint_pval <= p.coint_pvalue_loose and
            hl <= p.max_half_life * 1.5
        )

        status = "PASS" if passes else ("WATCHLIST" if watchlist else "FAIL")

        return {
            "Asset_Y":            y,
            "Asset_X":            x,
            "Status":             status,
            "Coint_Pvalue":       round(coint_pval,  4),
            "ADF_Pvalue":         round(adf_pval,    4),
            "Beta":               round(beta,        4),
            "Half_Life":          round(hl,          2),
            "Hurst":              round(hurst,       4),
            "Hurst_Consistency":  round(hurst_consistency, 3),
            "Correlation":        round(corr,        4),
            "Corr_Stability":     round(corr_stability, 4),
        }

    def _johansen_confirms(self, sy: pd.Series, sx: pd.Series) -> bool:
        """
        2-asset Johansen trace test as confirmation. Returns True if at least
        one cointegrating vector exists at the configured significance level.
        Fails OPEN (returns True) on any error so a test failure never drops a
        pair that already passed Engle-Granger.
        """
        try:
            data = np.column_stack([sy.values, sx.values])
            res  = coint_johansen(data, 0, 1)   # det_order=0, k_ar_diff=1
            sig  = max(0, min(2, self.p.johansen_sig_level))
            trace_stat = res.lr1[0]             # trace stat for r=0
            crit_val   = res.cvt[0, sig]        # critical value at sig level
            return bool(trace_stat > crit_val)  # reject r=0 → ≥1 coint vector
        except Exception:
            return True

    def _half_life(self, spread: pd.Series) -> float:
        try:
            spread  = spread.dropna()
            lag     = spread.shift(1).dropna()
            delta   = spread.diff().dropna()
            n       = min(len(lag), len(delta))
            lag, delta = lag.iloc[:n], delta.iloc[:n]
            import statsmodels.api as sm
            model   = sm.OLS(delta, sm.add_constant(lag)).fit()
            kappa   = -model.params.iloc[1]
            if kappa <= 0:
                return np.inf
            return float(np.log(2) / kappa)
        except Exception:
            return np.inf

    def _hurst(self, series: pd.Series, max_lag: int = 20) -> float:
        arr = series.dropna().values
        if len(arr) < max_lag * 2:
            return 0.5
        lags = range(2, max_lag)
        tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
        try:
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            return float(poly[0])
        except Exception:
            return 0.5

    def _hurst_consistency(self, spread: pd.Series) -> float:
        """
        Fraction of rolling windows where Hurst < threshold.
        High consistency = reliably mean-reverting, not just occasionally.
        """
        p       = self.p
        window  = p.stability_window
        arr     = spread.dropna().values
        n       = len(arr)

        if n < window * 2:
            return 0.0

        mr_count = 0
        total    = 0

        for start in range(0, n - window, window // 2):
            end   = start + window
            chunk = arr[start:end]
            h     = self._hurst(pd.Series(chunk))
            if h < p.hurst_mr_threshold:
                mr_count += 1
            total += 1

        return mr_count / total if total > 0 else 0.0

    def _empty_pair(self, y, x, reason) -> dict:
        return {
            "Asset_Y": y, "Asset_X": x, "Status": "FAIL",
            "Coint_Pvalue": 1.0, "ADF_Pvalue": 1.0, "Beta": 0.0,
            "Half_Life": np.inf, "Hurst": 0.5, "Hurst_Consistency": 0.0,
            "Correlation": 0.0, "Corr_Stability": 1.0,
        }


# ============================================================
#  SINGLE ASSET SCREENER
# ============================================================

class SingleAssetScreener:
    """
    Screens individual assets for RSI reversion and Bollinger Band
    suitability — the expanded MR strategies that don't need pairs.

    Metrics
    -------
    - Hurst exponent (full history + rolling consistency)
    - RSI range coverage — how often does RSI hit extreme zones?
    - BB touch frequency — how often does price touch the bands?
    - Volatility regime — is vol stable enough for BB to be meaningful?
    - Mean reversion half-life of price itself
    """

    def __init__(self, params: UniverseScreenerParams):
        self.p = params

    def screen(self, prices: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for ticker in prices.columns:
            row = self._score_asset(prices[ticker], ticker)
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("MR_Score", ascending=False).reset_index(drop=True)
        return df

    def _score_asset(self, series: pd.Series, ticker: str) -> dict:
        series = series.dropna()
        if len(series) < 100:
            return {"Ticker": ticker, "MR_Score": 0.0}

        # Hurst on price
        hurst = self._hurst(series)

        # Hurst consistency
        hurst_consistency = self._hurst_consistency(series)

        # RSI
        rsi = self._compute_rsi(series, 14)
        rsi_oversold_pct   = float((rsi < 30).mean())
        rsi_overbought_pct = float((rsi > 70).mean())
        rsi_extreme_pct    = rsi_oversold_pct + rsi_overbought_pct

        # Bollinger Band touch frequency
        ma    = series.rolling(20).mean()
        std   = series.rolling(20).std()
        upper = ma + 2 * std
        lower = ma - 2 * std
        bb_touch_pct = float(((series > upper) | (series < lower)).mean())

        # Volatility stability (low vol-of-vol = BB bands more reliable)
        rv       = series.pct_change(fill_method=None).rolling(21).std() * np.sqrt(252)
        vov      = float(rv.std() / rv.mean()) if rv.mean() > 0 else 1.0

        # Half-life of price mean reversion (using OU on demeaned price)
        hl = self._half_life(series - series.rolling(60).mean().fillna(method="bfill"))

        # Composite MR score (0–1)
        # Weights: Hurst 40%, RSI extremes 20%, BB touches 20%, consistency 20%
        hurst_score   = max(0, (0.5 - hurst) / 0.5)          # 1 = H=0, 0 = H=0.5
        rsi_score     = min(rsi_extreme_pct / 0.20, 1.0)      # normalised to 20% extreme
        bb_score      = min(bb_touch_pct    / 0.10, 1.0)      # normalised to 10% touch
        consist_score = hurst_consistency

        mr_score = (
            0.40 * hurst_score   +
            0.20 * rsi_score     +
            0.20 * bb_score      +
            0.20 * consist_score
        )

        # Recommended strategy
        if hurst < 0.35 and hurst_consistency > 0.70:
            rec = "OU + RSI + BB"
        elif hurst < 0.45:
            rec = "RSI + BB"
        elif rsi_extreme_pct > 0.15:
            rec = "RSI only"
        elif bb_touch_pct > 0.08:
            rec = "BB only"
        else:
            rec = "Momentum"

        return {
            "Ticker":            ticker,
            "MR_Score":          round(mr_score,         3),
            "Hurst":             round(hurst,            4),
            "Hurst_Consistency": round(hurst_consistency,3),
            "RSI_Extreme_%":     round(rsi_extreme_pct * 100, 2),
            "BB_Touch_%":        round(bb_touch_pct    * 100, 2),
            "Half_Life":         round(hl,              2),
            "Vol_of_Vol":        round(vov,             3),
            "Recommended":       rec,
        }

    def _compute_rsi(self, series: pd.Series, window: int = 14) -> pd.Series:
        delta    = series.diff()
        gain     = delta.clip(lower=0).ewm(com=window - 1, adjust=False).mean()
        loss     = (-delta).clip(lower=0).ewm(com=window - 1, adjust=False).mean()
        rs       = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def _hurst(self, series: pd.Series, max_lag: int = 20) -> float:
        arr = series.dropna().values
        if len(arr) < max_lag * 2:
            return 0.5
        lags = range(2, max_lag)
        tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
        try:
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            return float(poly[0])
        except Exception:
            return 0.5

    def _hurst_consistency(self, spread: pd.Series) -> float:
        p      = self.p
        window = p.stability_window
        arr    = spread.dropna().values
        n      = len(arr)
        if n < window * 2:
            return 0.0
        mr_count = 0
        total    = 0
        for start in range(0, n - window, window // 2):
            chunk = arr[start:start + window]
            h     = self._hurst(pd.Series(chunk))
            if h < p.hurst_mr_threshold:
                mr_count += 1
            total += 1
        return mr_count / total if total > 0 else 0.0

    def _half_life(self, spread: pd.Series) -> float:
        try:
            spread = spread.dropna()
            lag    = spread.shift(1).dropna()
            delta  = spread.diff().dropna()
            n      = min(len(lag), len(delta))
            import statsmodels.api as sm
            model  = sm.OLS(delta.iloc[:n], sm.add_constant(lag.iloc[:n])).fit()
            kappa  = -model.params.iloc[1]
            if kappa <= 0:
                return np.inf
            return float(np.log(2) / kappa)
        except Exception:
            return np.inf


# ============================================================
#  MOMENTUM UNIVERSE SCREENER
# ============================================================

class MomentumUniverseScreener:
    """
    Screens assets for momentum strategy suitability.

    Good momentum assets have:
    - Hurst > 0.55 (trending, not mean-reverting)
    - High cross-sectional dispersion (assets move differently from each other)
    - Consistent trend persistence across time windows
    - Low correlation with each other (for cross-sectional ranking to work)
    """

    def __init__(self, params: UniverseScreenerParams):
        self.p = params

    def screen(self, prices: pd.DataFrame) -> dict:
        returns  = prices.pct_change(fill_method=None).dropna()
        rows     = []

        for ticker in prices.columns:
            series = prices[ticker]
            ret    = returns[ticker]

            hurst = self._hurst(series)

            # Autocorrelation of returns (positive = momentum persists)
            ac1 = float(ret.autocorr(lag=1))
            ac5 = float(ret.autocorr(lag=5))

            # Trend consistency — fraction of 60d windows with positive momentum
            trend_consistency = self._trend_consistency(series)

            # Momentum score
            hurst_score  = max(0, (hurst - 0.5) / 0.5)
            ac_score     = max(0, (ac1 + ac5) / 2)
            trend_score  = trend_consistency

            mom_score = (
                0.50 * hurst_score  +
                0.25 * ac_score     +
                0.25 * trend_score
            )

            rows.append({
                "Ticker":             ticker,
                "Mom_Score":          round(mom_score,         3),
                "Hurst":              round(hurst,             4),
                "AC_Lag1":            round(ac1,               4),
                "AC_Lag5":            round(ac5,               4),
                "Trend_Consistency":  round(trend_consistency, 3),
            })

        asset_df = pd.DataFrame(rows).sort_values(
            "Mom_Score", ascending=False
        ).reset_index(drop=True)

        # Cross-sectional dispersion (higher = better for CS momentum)
        dispersion = float(returns.std(axis=1).mean())

        # Average pairwise correlation (lower = better for CS ranking)
        corr        = returns.corr()
        mask        = ~np.eye(len(corr), dtype=bool)
        avg_corr    = float(np.nanmean(corr.values[mask])) if mask.any() else 0.0

        return {
            "asset_scores":    asset_df,
            "dispersion":      round(dispersion, 6),
            "avg_corr":        round(avg_corr,   4),
            "universe_quality": "Good" if dispersion > 0.005 and avg_corr < 0.80
                                else "Marginal" if dispersion > 0.002
                                else "Poor",
        }

    def _hurst(self, series: pd.Series, max_lag: int = 20) -> float:
        arr = series.dropna().values
        if len(arr) < max_lag * 2:
            return 0.5
        lags = range(2, max_lag)
        tau  = [np.std(np.subtract(arr[lag:], arr[:-lag])) for lag in lags]
        try:
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            return float(poly[0])
        except Exception:
            return 0.5

    def _trend_consistency(self, series: pd.Series, window: int = 60) -> float:
        arr     = series.dropna().values
        n       = len(arr)
        if n < window * 2:
            return 0.0
        pos = 0
        total = 0
        for start in range(0, n - window, window // 2):
            chunk = arr[start:start + window]
            if chunk[-1] > chunk[0]:
                pos += 1
            total += 1
        return pos / total if total > 0 else 0.0


# ============================================================
#  UNIVERSE SCREENER — MAIN CLASS
# ============================================================

class UniverseScreener:
    """
    Full universe screening pipeline.

    Runs all sub-screeners and produces a single ranked report
    showing which assets and pairs are best suited for each strategy.

    Usage
    -----
    screener = UniverseScreener(prices, params)
    result   = screener.run()

    Key outputs
    -----------
    result["pair_ranking"]        — best pairs for OU/pairs trading, ranked
    result["single_asset_ranking"]— best single assets for RSI+BB MR
    result["momentum_ranking"]    — best assets for momentum strategy
    result["clusters"]            — correlation clusters
    result["recommended_universe"]— final shortlist per strategy
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        params: Optional[UniverseScreenerParams] = None,
    ):
        self.prices = prices
        self.params = params or UniverseScreenerParams()

        self.clusterer        = CorrelationClusterer(self.params)
        self.coint_screener   = CointegrationScreener(self.params)
        self.single_screener  = SingleAssetScreener(self.params)
        self.mom_screener     = MomentumUniverseScreener(self.params)

    # ----------------------------------------------------------
    def run(self) -> dict:
        p = self.params

        if p.verbose:
            print(f"\n  [Screener] {len(self.prices.columns)} assets | "
                  f"{len(self.prices)} days of history")

        # ── 1. Correlation clustering ────────────────────────
        if p.verbose:
            print("  [Screener] Step 1/4 — Correlation clustering...")
        cluster_result = self.clusterer.cluster(self.prices)

        if p.verbose:
            print(f"    Found {cluster_result['n_clusters']} clusters")
            for cid, stats in cluster_result["clusters"].items():
                print(f"    Cluster {cid}: {stats['members']}  "
                      f"avg_corr={stats['avg_corr']}")

        # ── 2. Cointegration screening ───────────────────────
        if p.verbose:
            print("  [Screener] Step 2/4 — Cointegration screening...")

        # Decide which pairs get the (expensive) cointegration test.
        all_pairs = list(itertools.combinations(self.prices.columns, 2))
        if len(all_pairs) <= p.prefilter_min_pairs:
            # Small universe: test every pair (unchanged behaviour).
            pairs_to_test = all_pairs
        else:
            # Large universe: fast correlation pre-filter. Keep every pair whose
            # |returns correlation| clears the floor — this catches cointegrated
            # pairs that hierarchical clustering would have split across groups
            # (more thorough than the old cluster-only screen), while skipping
            # the near-uncorrelated majority that is almost never cointegrated.
            corr  = cluster_result["corr_matrix"]
            floor = p.coint_corr_prefilter
            pairs_to_test = [
                (y, x) for y, x in all_pairs
                if abs(float(corr.loc[y, x])) >= floor
            ]
            if p.verbose:
                print(f"    Pre-filter: {len(pairs_to_test)}/{len(all_pairs)} pairs "
                      f"clear |corr|>={floor} → cointegration test")

        pair_df = self.coint_screener.screen(self.prices, pairs_to_test)

        if p.verbose:
            passes    = len(pair_df[pair_df["Status"] == "PASS"])    if not pair_df.empty else 0
            watchlist = len(pair_df[pair_df["Status"] == "WATCHLIST"]) if not pair_df.empty else 0
            print(f"    {passes} pairs PASS | {watchlist} on WATCHLIST")

        # ── 3. Single asset screening ────────────────────────
        if p.verbose:
            print("  [Screener] Step 3/4 — Single asset MR screening...")
        single_df = self.single_screener.screen(self.prices)

        # ── 4. Momentum screening ────────────────────────────
        if p.verbose:
            print("  [Screener] Step 4/4 — Momentum universe quality...")
        mom_result = self.mom_screener.screen(self.prices)

        if p.verbose:
            print(f"    Universe quality: {mom_result['universe_quality']} "
                  f"(dispersion={mom_result['dispersion']:.5f}, "
                  f"avg_corr={mom_result['avg_corr']:.3f})")

        # ── 5. Build recommended universe ────────────────────
        recommended = self._build_recommendations(
            pair_df, single_df, mom_result
        )

        return {
            "clusters":             cluster_result["clusters"],
            "corr_matrix":          cluster_result["corr_matrix"],
            "pair_ranking":         pair_df,
            "single_asset_ranking": single_df,
            "momentum_ranking":     mom_result["asset_scores"],
            "momentum_quality":     mom_result,
            "recommended_universe": recommended,
        }

    # ----------------------------------------------------------
    def _build_recommendations(
        self,
        pair_df:   pd.DataFrame,
        single_df: pd.DataFrame,
        mom_result: dict,
    ) -> dict:
        p = self.params

        # Best pairs for OU / pairs trading
        if not pair_df.empty:
            passing   = pair_df[pair_df["Status"] == "PASS"]
            watchlist = pair_df[pair_df["Status"] == "WATCHLIST"]
            top_pairs = passing.head(p.top_n_pairs)
        else:
            top_pairs = pd.DataFrame()
            watchlist = pd.DataFrame()

        # Best single assets for expanded MR
        top_mr_assets = single_df.head(p.top_n_pairs) if not single_df.empty else pd.DataFrame()

        # Best assets for momentum
        mom_df      = mom_result["asset_scores"]
        top_mom     = mom_df[mom_df["Mom_Score"] > 0.2].head(p.top_n_pairs) \
                      if not mom_df.empty else pd.DataFrame()

        # Overlap check — assets good for both MR and momentum (rare but interesting)
        if not top_mr_assets.empty and not top_mom.empty:
            mr_tickers  = set(top_mr_assets["Ticker"].tolist())
            mom_tickers = set(top_mom["Ticker"].tolist())
            overlap     = mr_tickers & mom_tickers
        else:
            overlap = set()

        return {
            "pairs_trading":    top_pairs,
            "stat_arb_pairs":   top_pairs,         # same pool, different usage
            "mean_reversion":   top_mr_assets,
            "momentum":         top_mom,
            "watchlist_pairs":  watchlist,
            "mr_mom_overlap":   list(overlap),     # assets that suit both
        }

    # ----------------------------------------------------------
    def print_report(self, result: dict):
        """Prints a clean formatted screening report."""
        print("\n" + "="*60)
        print("  UNIVERSE SCREENING REPORT")
        print("="*60)

        # Clusters
        print(f"\n  CORRELATION CLUSTERS ({len(result['clusters'])} found)")
        print("  " + "-"*40)
        for cid, stats in result["clusters"].items():
            print(f"  Cluster {cid}  [{stats['avg_corr']:.2f} avg corr]: "
                  f"{', '.join(stats['members'])}")

        # Pair ranking
        pair_df = result["pair_ranking"]
        if not pair_df.empty:
            print(f"\n  PAIR COINTEGRATION RANKING")
            print("  " + "-"*40)
            display_cols = ["Asset_Y", "Asset_X", "Status", "Coint_Pvalue",
                            "Half_Life", "Hurst", "Hurst_Consistency", "Correlation"]
            print(pair_df[display_cols].to_string(index=False))
        else:
            print("\n  No pairs tested.")

        # Single asset MR
        print(f"\n  SINGLE ASSET MEAN REVERSION RANKING")
        print("  " + "-"*40)
        print(result["single_asset_ranking"].to_string(index=False))

        # Momentum
        print(f"\n  MOMENTUM UNIVERSE QUALITY: "
              f"{result['momentum_quality']['universe_quality']}")
        print("  " + "-"*40)
        print(result["momentum_ranking"].to_string(index=False))

        # Recommendations
        rec = result["recommended_universe"]
        print(f"\n  RECOMMENDED UNIVERSE PER STRATEGY")
        print("  " + "-"*40)

        if not rec["pairs_trading"].empty:
            print(f"\n  Pairs Trading / OU ({len(rec['pairs_trading'])} pairs):")
            for _, row in rec["pairs_trading"].iterrows():
                print(f"    {row['Asset_Y']} / {row['Asset_X']}  "
                      f"p={row['Coint_Pvalue']}  HL={row['Half_Life']}d  "
                      f"H={row['Hurst']}")
        else:
            print("\n  Pairs Trading: No pairs passed filters.")
            if not rec["watchlist_pairs"].empty:
                print(f"  Watchlist ({len(rec['watchlist_pairs'])} pairs — "
                      f"relax coint threshold to use):")
                for _, row in rec["watchlist_pairs"].head(5).iterrows():
                    print(f"    {row['Asset_Y']} / {row['Asset_X']}  "
                          f"p={row['Coint_Pvalue']}  HL={row['Half_Life']}d")

        if not rec["mean_reversion"].empty:
            print(f"\n  Expanded MR (RSI+BB) top assets:")
            for _, row in rec["mean_reversion"].head(5).iterrows():
                print(f"    {row['Ticker']}  score={row['MR_Score']}  "
                      f"H={row['Hurst']}  rec={row['Recommended']}")

        if not rec["momentum"].empty:
            print(f"\n  Momentum top assets:")
            for _, row in rec["momentum"].head(5).iterrows():
                print(f"    {row['Ticker']}  score={row['Mom_Score']}  "
                      f"H={row['Hurst']}  trend={row['Trend_Consistency']}")

        if rec["mr_mom_overlap"]:
            print(f"\n  Assets good for BOTH MR and Momentum: "
                  f"{rec['mr_mom_overlap']}")

        print("\n" + "="*60)
