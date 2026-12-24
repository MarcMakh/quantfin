"""
ml_signal_filter.py
===================
A Random Forest meta-classifier that sits on top of existing strategy
signals and learns which ones are worth taking.

Concept
-------
Your strategies generate signals based on fixed rules (z > 2.0, RSI < 30,
etc.). But not every signal that passes the rules is equally likely to
profit. Market conditions, volatility state, regime, time-of-year, and the
behaviour of correlated assets all modulate how good a given signal is.

A Random Forest learns these interactions automatically from historical
data. It is given: the raw signal, plus a set of "context" features
describing market conditions at the time. It outputs a probability (0-1)
that the signal will be profitable. If that probability is below the
confidence threshold, the signal is filtered out.

Why Random Forest (not a neural net or XGBoost)
------------------------------------------------
- Naturally handles the small sample sizes in financial backtests
- Does not overfit as aggressively as deep models
- Feature importances tell you which market conditions matter most
- No scaling required — robust to outliers in financial data
- Fast to train and retrain (can re-fit every WFO window)

How it integrates
-----------------
1. Train on historical signal + outcome pairs from backtest results
2. At inference time, compute context features from current market data
3. For each raw signal, ask the RF: "given current conditions, should I
   take this trade?" If P(profit) < confidence_threshold: suppress signal.

This does NOT change entry/exit logic. It is a gate that sits in front of
the existing signal generators.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class MLFilterParams:

    # --- Model ---
    n_estimators:        int   = 200     # Number of trees in forest
    max_depth:           Optional[int] = 5    # Depth limit — prevents overfitting
    min_samples_leaf:    int   = 10      # Min samples per leaf — prevents overfitting
    random_state:        int   = 42

    # --- Training ---
    min_training_samples: int  = 100     # Minimum trades needed before filter activates
    train_lookback:       int  = 504     # Days of history to train on (2 years)
    retrain_every:        int  = 63      # Retrain every N days (quarterly)

    # --- Inference ---
    confidence_threshold: float = 0.55   # Only pass signals with P(profit) >= this
    # At 0.55: filter removes ~30% of signals, keeps high-quality ones
    # At 0.60: more aggressive filtering, fewer but better trades
    # At 0.50: no filtering (passes everything)

    # --- Feature engineering ---
    vol_windows:    list = field(default_factory=lambda: [5, 21, 63])
    return_windows: list = field(default_factory=lambda: [1, 5, 21])
    rsi_window:     int  = 14

    # --- Outcome definition ---
    forward_return_days: int   = 10      # How many days forward to measure profit
    # A signal is labelled +1 (profitable) if forward return > 0
    # after transaction costs, else labelled 0

    verbose: bool = False


# ============================================================
#  FEATURE BUILDER
# ============================================================

class FeatureBuilder:
    """
    Constructs a rich feature matrix from raw price data and signal
    context. Features describe market conditions at the moment each
    signal fires — giving the classifier the context it needs to
    distinguish good signals from bad ones.

    Feature groups
    --------------
    1. Signal features    — the raw signal strength (z-score, RSI value etc.)
    2. Volatility features — how volatile the market is right now
    3. Trend features      — is the market trending or mean-reverting?
    4. Momentum features   — recent price direction and speed
    5. Cross-asset features — what are correlated assets doing?
    6. Calendar features   — time-of-year effects (January effect etc.)
    """

    def __init__(self, params: MLFilterParams):
        self.p = params

    def build(self, prices: pd.DataFrame,
              signal_series: pd.Series,
              ticker: str) -> pd.DataFrame:
        """
        Build feature DataFrame aligned to signal_series index.
        Only rows where signal != 0 are returned (non-signal days
        are not training examples).
        """
        p = self.p
        price = prices[ticker].dropna() if ticker in prices.columns else prices.iloc[:, 0]

        features = pd.DataFrame(index=prices.index)

        # --- 1. Signal strength ---
        features["signal_raw"] = signal_series.reindex(prices.index).fillna(0)

        # --- 2. Volatility features ---
        rets = price.pct_change(fill_method=None)
        for w in p.vol_windows:
            features[f"vol_{w}d"]      = rets.rolling(w).std() * np.sqrt(252)
        features["vol_ratio_5_21"]     = (
            rets.rolling(5).std() / rets.rolling(21).std().clip(lower=1e-8)
        )
        features["vol_ratio_21_63"]    = (
            rets.rolling(21).std() / rets.rolling(63).std().clip(lower=1e-8)
        )

        # --- 3. Trend / Hurst-proxy features ---
        # Autocorrelation at lag 1 and 5 — vectorised rolling formula
        # autocorr(lag=k) = cov(r_t, r_{t-k}) / (std(r_t) * std(r_{t-k}))
        # All operations are native pandas rolling — Cython-compiled,
        # ~100x faster than rolling.apply(lambda: autocorr).
        w = 21
        r_lag1 = rets.shift(1)
        r_lag5 = rets.shift(5)
        std_r  = rets.rolling(w).std().replace(0, np.nan)
        features["autocorr_1"] = (
            rets.rolling(w).cov(r_lag1) /
            (std_r * r_lag1.rolling(w).std().replace(0, np.nan))
        ).fillna(0).clip(-1, 1)
        features["autocorr_5"] = (
            rets.rolling(w).cov(r_lag5) /
            (std_r * r_lag5.rolling(w).std().replace(0, np.nan))
        ).fillna(0).clip(-1, 1)

        # --- 4. Momentum features ---
        for w in p.return_windows:
            features[f"ret_{w}d"] = rets.rolling(w).sum()

        # RSI
        delta     = price.diff()
        gain      = delta.clip(lower=0).rolling(p.rsi_window).mean()
        loss      = (-delta.clip(upper=0)).rolling(p.rsi_window).mean().clip(lower=1e-8)
        features["rsi"] = 100 - (100 / (1 + gain / loss))

        # Distance from 20-day and 50-day MA
        features["dist_ma20"] = (price - price.rolling(20).mean()) / price.rolling(20).mean().clip(lower=1e-8)
        features["dist_ma50"] = (price - price.rolling(50).mean()) / price.rolling(50).mean().clip(lower=1e-8)

        # --- 5. Cross-asset features ---
        if len(prices.columns) > 1:
            port_rets = prices.pct_change(fill_method=None).mean(axis=1)
            features["portfolio_ret_5d"] = port_rets.rolling(5).sum()
            features["portfolio_vol_21d"]= port_rets.rolling(21).std() * np.sqrt(252)

        # --- 6. Calendar features ---
        features["month"]         = features.index.month
        features["day_of_week"]   = features.index.dayofweek
        features["quarter"]       = features.index.quarter

        # Keep only signal-active rows, drop NaNs
        mask     = features["signal_raw"].abs() > 0
        features = features[mask].dropna()

        return features

    def build_outcome(self, prices: pd.DataFrame,
                      signal_series: pd.Series,
                      ticker: str,
                      transaction_cost: float = 0.002) -> pd.Series:
        """
        Compute binary outcome for each signal:
        +1 if forward return (in signal direction) > transaction cost
         0 otherwise
        """
        price    = prices[ticker] if ticker in prices.columns else prices.iloc[:, 0]
        fwd_ret  = price.pct_change(self.p.forward_return_days).shift(-self.p.forward_return_days)
        direction= signal_series.reindex(prices.index).fillna(0)
        pnl      = direction * fwd_ret - transaction_cost

        mask     = direction.abs() > 0
        outcome  = (pnl[mask] > 0).astype(int)
        return outcome


# ============================================================
#  RANDOM FOREST CLASSIFIER
# ============================================================

class SignalClassifier:
    """
    Trains and stores the Random Forest model. Handles the full
    train / predict / retrain lifecycle.
    """

    def __init__(self, params: MLFilterParams):
        self.p          = params
        self.model      = None
        self.last_train = None
        self.feature_cols: list = []
        self.trained    = False
        self.n_training_samples = 0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> bool:
        """
        Train the classifier. Returns True if training succeeded.
        Requires min_training_samples examples — fewer than this
        and the forest is not statistically meaningful.
        """
        if len(X) < self.p.min_training_samples:
            if self.p.verbose:
                print(f"  [MLFilter] Insufficient training data: "
                      f"{len(X)} < {self.p.min_training_samples} required")
            return False

        # Align X and y
        common = X.index.intersection(y.index)
        X_fit  = X.loc[common]
        y_fit  = y.loc[common]

        if len(X_fit) < self.p.min_training_samples:
            return False

        # Check class balance — need both classes present
        if y_fit.nunique() < 2:
            if self.p.verbose:
                print("  [MLFilter] Only one class in training data — skipping")
            return False

        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError:
            print("  [MLFilter] scikit-learn not installed. Run: pip install scikit-learn")
            return False

        self.model = RandomForestClassifier(
            n_estimators     = self.p.n_estimators,
            max_depth        = self.p.max_depth,
            min_samples_leaf = self.p.min_samples_leaf,
            random_state     = self.p.random_state,
            n_jobs           = -1,
            class_weight     = "balanced",   # handles class imbalance
        )

        self.model.fit(X_fit.values, y_fit.values)
        self.feature_cols        = list(X_fit.columns)
        self.n_training_samples  = len(X_fit)
        self.trained             = True
        self.last_train          = X.index[-1]

        if self.p.verbose:
            oob_ok = hasattr(self.model, 'oob_score_')
            print(f"  [MLFilter] Trained on {len(X_fit)} samples | "
                  f"Features: {len(self.feature_cols)} | "
                  f"Classes: {dict(zip(*np.unique(y_fit, return_counts=True)))}")

        return True

    def predict_proba(self, X_row: pd.Series) -> float:
        """
        Predict P(profitable) for a single signal row.
        Returns 0.5 if model not trained (neutral — no filtering).
        """
        if not self.trained or self.model is None:
            return 0.5

        try:
            # Select and order features to match training
            x = X_row.reindex(self.feature_cols).fillna(0).values.reshape(1, -1)
            proba = self.model.predict_proba(x)
            # Class 1 = profitable
            classes = list(self.model.classes_)
            return float(proba[0][classes.index(1)]) if 1 in classes else 0.5
        except Exception:
            return 0.5

    def needs_retraining(self, current_date) -> bool:
        if not self.trained or self.last_train is None:
            return True
        if hasattr(current_date, 'date'):
            current_date = pd.Timestamp(current_date)
        days_since = (current_date - self.last_train).days
        return days_since >= self.p.retrain_every

    @property
    def feature_importances(self) -> Optional[pd.Series]:
        if not self.trained:
            return None
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols
        ).sort_values(ascending=False)


# ============================================================
#  MAIN FILTER CLASS
# ============================================================

class MLSignalFilter:
    """
    The main entry point. Wraps any strategy's signal series and
    filters out low-confidence signals using a trained Random Forest.

    Usage
    -----
        # After running your strategy:
        signals_df = momentum_strategy.run_all()

        # Wrap with the filter:
        ml_filter = MLSignalFilter(prices, MLFilterParams())
        ml_filter.train(signals_df["Signal"], ticker="GLD")

        # Filter new signals:
        filtered = ml_filter.filter(signals_df["Signal"], ticker="GLD")

    The filter passes signals where P(profit) >= confidence_threshold.
    All other signals are set to 0 (suppressed).
    """

    def __init__(self, prices: pd.DataFrame,
                 params: Optional[MLFilterParams] = None):
        self.prices      = prices
        self.p           = params or MLFilterParams()
        self.fb          = FeatureBuilder(self.p)
        self.classifiers: dict = {}   # one classifier per ticker

    # ----------------------------------------------------------
    def train(self, signal_series: pd.Series,
              ticker: str,
              force: bool = False) -> dict:
        """
        Train the classifier for a given ticker using historical signal
        outcomes. Call this once before calling filter().

        Parameters
        ----------
        signal_series : pd.Series
            Historical positions (+1, -1, 0) from the strategy.
        ticker        : str
            Asset ticker — one model is trained per asset.
        force         : bool
            Force retraining even if model is fresh.

        Returns
        -------
        dict with training metadata.
        """
        if ticker not in self.classifiers:
            self.classifiers[ticker] = SignalClassifier(self.p)

        clf = self.classifiers[ticker]

        current_date = self.prices.index[-1]
        if not force and not clf.needs_retraining(current_date):
            return {"trained": False, "reason": "Model still fresh"}

        # Restrict to training lookback
        lookback_start = self.prices.index[-1] - pd.Timedelta(
            days=self.p.train_lookback
        )
        prices_train = self.prices[self.prices.index >= lookback_start]

        X = self.fb.build(prices_train, signal_series, ticker)
        y = self.fb.build_outcome(prices_train, signal_series, ticker)

        success = clf.fit(X, y)

        return {
            "trained":    success,
            "ticker":     ticker,
            "n_samples":  clf.n_training_samples,
            "n_features": len(clf.feature_cols),
            "importances": clf.feature_importances,
        }

    # ----------------------------------------------------------
    def filter(self, signal_series: pd.Series,
               ticker: str) -> pd.Series:
        """
        Apply the trained filter to a signal series.
        Returns a filtered signal series with suppressed signals set to 0.
        """
        if ticker not in self.classifiers or not self.classifiers[ticker].trained:
            # No model — pass everything through unchanged
            return signal_series

        clf      = self.classifiers[ticker]
        filtered = signal_series.copy()
        X_all    = self.fb.build(self.prices, signal_series, ticker)

        for idx in X_all.index:
            if idx not in filtered.index:
                continue
            if filtered[idx] == 0:
                continue
            x_row = X_all.loc[idx]
            prob  = clf.predict_proba(x_row)
            if prob < self.p.confidence_threshold:
                filtered[idx] = 0   # suppress low-confidence signal

        return filtered

    # ----------------------------------------------------------
    def train_and_filter(self, signal_series: pd.Series,
                         ticker: str) -> dict:
        """
        Convenience method: train on the full history then filter.
        Most useful in a WFO context where IS data trains the model
        and OOS data gets filtered.
        """
        train_result    = self.train(signal_series, ticker)
        filtered_series = self.filter(signal_series, ticker)

        n_original  = (signal_series.abs() > 0).sum()
        n_filtered  = (filtered_series.abs() > 0).sum()
        n_suppressed= n_original - n_filtered

        if self.p.verbose:
            print(f"  [MLFilter] {ticker}: {n_original} signals → "
                  f"{n_filtered} kept | {n_suppressed} suppressed "
                  f"({n_suppressed/max(n_original,1)*100:.0f}% filtered)")

        return {
            "filtered_signals":  filtered_series,
            "train_result":      train_result,
            "n_original":        int(n_original),
            "n_kept":            int(n_filtered),
            "n_suppressed":      int(n_suppressed),
            "filter_rate":       round(n_suppressed / max(n_original, 1), 4),
            "importances":       self.classifiers.get(ticker,
                                 SignalClassifier(self.p)).feature_importances,
        }

    # ----------------------------------------------------------
    def get_importances(self, ticker: str) -> Optional[pd.Series]:
        clf = self.classifiers.get(ticker)
        return clf.feature_importances if clf else None
