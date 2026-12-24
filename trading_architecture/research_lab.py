"""
research_lab.py
===============
Honest evaluation harness for cross-sectional signal ideas.

Why this exists
---------------
The 2026-08-21 validity audit found the pipeline could not fail a strategy:
allocation ran off full-sample in-sample numbers, the walk-forward validated a
different strategy than the one deployed, and the Monte Carlo significance test
was mathematically incapable of rejecting anything. Those are fixed in the
pipeline itself. This module is the other half — the place to test a NEW idea
before it gets anywhere near `config.py`, using measures that can come back
negative.

What it measures, and why each one
----------------------------------
* ``rank_ic``          — Spearman correlation between a signal and next period's
  return, computed WITHIN each cross-section. This is the cleanest "is there any
  information here" test and it is largely immune to universe-level survivorship
  bias, because the bias sits in both the signal and the returns being ranked.
* ``quantile_spread``  — top minus bottom bucket. Catches signals that are
  monotonic (real) versus ones driven by one extreme tail (usually a data error
  or a single lucky name).
* ``long_short``       — removes the common market factor. If a long-only book
  looks good but the long-short spread does not, what you have is beta, not
  alpha.
* ``effective_breadth``— N / (1 + (N-1)·rho). The number of INDEPENDENT bets,
  which is what the fundamental law (IR ≈ IC·sqrt(breadth)) actually needs.
  Counting instruments is misleading: 165 correlated ETFs measured 2.5 effective
  bets against 2.7 for a 35-name stock book.
* ``years_to_significance`` — given an observed effect and its tracking error,
  how long until it could be proven. Usually the number that ends the argument.

Everything reports a Newey-West t-statistic, not a raw one: monthly-rebalanced
books produce autocorrelated excess returns, and an OLS standard error
overstates significance by roughly sqrt(holding period).

Discipline this module cannot enforce for you
---------------------------------------------
1. Pre-register the variants you intend to test, before looking at results.
2. Split the sample and keep the holdout untouched while choosing.
3. Count your trials. Ten looks turn a t>2 bar into roughly t>2.6.
4. A signal that only works in the full sample, and not in both halves, is a
   story you told yourself.

Usage
-----
    import research_lab as rl
    panel = rl.Panel(prices)                       # DataFrame, dates x tickers
    sig   = lambda loc: prices.iloc[loc-21] / prices.iloc[loc-252] - 1
    print(rl.report(panel, {"12-1 momentum": sig}))
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd


# ── statistics ────────────────────────────────────────────────────────────

def newey_west_t(x) -> float:
    """t-statistic for mean(x) != 0 with a Bartlett-kernel HAC variance.

    Same estimator the orchestrator's benchmark gate uses, so a number produced
    here is directly comparable to the bar a strategy has to clear to be funded
    (config.ORCHESTRATOR["min_excess_tstat"]).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 24:
        return 0.0
    mu = float(x.mean())
    e  = x - mu
    max_lag = min(int(4 * (n / 100) ** (2 / 9)), n - 1)
    var = float(e @ e) / n
    for lag in range(1, max_lag + 1):
        var += 2.0 * (1.0 - lag / (max_lag + 1)) * float(e[lag:] @ e[:-lag]) / n
    if var <= 0:
        return 0.0
    return float(mu / np.sqrt(var / n))


def effective_breadth(returns: pd.DataFrame) -> tuple:
    """(n_instruments, mean_pairwise_corr, effective_independent_bets).

    The count of instruments is not breadth. Correlation is the binding
    constraint: adding instruments that move together adds almost nothing.
    """
    r = returns.dropna(axis=1, thresh=int(len(returns) * 0.6))
    if r.shape[1] < 2:
        return r.shape[1], 0.0, float(r.shape[1])
    c = r.corr().values
    rho = float(np.nanmean(c[np.triu_indices_from(c, k=1)]))
    n = c.shape[1]
    return n, rho, float(n / (1 + (n - 1) * rho))


def years_to_significance(excess_ann: float, tracking_error_ann: float,
                          target_t: float = 2.0) -> float:
    """Years of data needed before an effect this size could be proven."""
    if excess_ann <= 0 or tracking_error_ann <= 0:
        return float("inf")
    return float((target_t * tracking_error_ann / excess_ann) ** 2)


# ── panel ─────────────────────────────────────────────────────────────────

@dataclass
class Panel:
    """A monthly cross-sectional panel built from daily prices.

    warmup_bars must exceed the longest lookback any signal uses, or early
    cross-sections silently evaluate on incomplete data.
    """
    prices:      pd.DataFrame
    warmup_bars: int   = 260
    min_names:   int   = 20
    min_price:   Optional[float] = None
    clip_return: Optional[tuple] = (-0.90, 2.00)

    def __post_init__(self):
        px = self.prices
        self.month_ends = px.resample("ME").last().index.intersection(px.index)
        self._mret = px.reindex(self.month_ends).pct_change(fill_method=None)

    def cross_sections(self, signal: Callable[[int], pd.Series]):
        """Yield (date, signal_values, next_period_returns) per rebalance.

        `signal` receives the integer bar location of the rebalance date and
        must not read past it. Forward returns start AT the rebalance, so a
        signal that ends at the rebalance bar has no overlap with them.
        """
        px = self.prices
        for i, d in enumerate(self.month_ends):
            loc = px.index.get_loc(d)
            if loc < self.warmup_bars or i + 1 >= len(self.month_ends):
                continue
            try:
                s = signal(loc)
            except Exception:
                continue
            if s is None:
                continue
            live = px.iloc[loc].notna()
            if self.min_price is not None:
                live &= px.iloc[loc] > self.min_price
            s = s[np.isfinite(s) & live]
            f = self._mret.iloc[i + 1].reindex(s.index)
            keep = s.index[np.isfinite(f)]
            if len(keep) < self.min_names:
                continue
            fwd = f.loc[keep]
            if self.clip_return:
                fwd = fwd.clip(*self.clip_return)
            yield d, s.loc[keep], fwd


# ── measures ──────────────────────────────────────────────────────────────

def rank_ic(panel: Panel, signal) -> pd.Series:
    """Per-period rank correlation of signal vs next-period return."""
    out = {}
    for d, s, f in panel.cross_sections(signal):
        out[d] = s.rank().corr(f.rank())
    return pd.Series(out).dropna()


def quantile_spread(panel: Panel, signal, n_buckets: int = 5) -> pd.DataFrame:
    """Mean forward return per signal bucket, per period (bucket 0 = lowest)."""
    rows = {}
    for d, s, f in panel.cross_sections(signal):
        if len(s) < n_buckets * 4:
            continue
        q = pd.qcut(s.rank(method="first"), n_buckets, labels=False)
        rows[d] = f.groupby(q).mean()
    return pd.DataFrame(rows).T.sort_index()


def long_short(panel: Panel, signal, frac: float = 0.20,
               cost_per_side: float = 0.0015) -> pd.DataFrame:
    """Long top / short bottom / equal-weight benchmark, per period.

    The long-short column is the one that matters for an alpha claim: it nets
    out the common factor. A long-only book that beats its benchmark while the
    spread is flat is harvesting beta with extra steps.
    """
    rec, prev_l, prev_s = {}, set(), set()
    for d, s, f in panel.cross_sections(signal):
        k = max(1, int(round(len(s) * frac)))
        o = s.sort_values(ascending=False)
        L, S = list(o.head(k).index), list(o.tail(k).index)
        turn = (len(set(L) ^ prev_l) + len(set(S) ^ prev_s)) / (2 * k)
        rec[d] = {
            "long":      float(f.reindex(L).mean()),
            "short":     float(f.reindex(S).mean()),
            "benchmark": float(f.mean()),
            "turnover":  turn,
        }
        prev_l, prev_s = set(L), set(S)
    df = pd.DataFrame(rec).T.sort_index()
    if df.empty:
        return df
    df["long_short"]   = df["long"] - df["short"] - df["turnover"] * cost_per_side * 2
    df["long_excess"]  = df["long"] - df["benchmark"] - df["turnover"] * cost_per_side
    return df


# ── reporting ─────────────────────────────────────────────────────────────

def report(panel: Panel, signals: dict, frac: float = 0.20,
           periods_per_year: int = 12) -> pd.DataFrame:
    """Score every signal on the measures that can come back negative.

    `n_trials` in the footer is not decoration: testing k signals and keeping
    the best one inflates the winner's t-statistic. Compare against roughly
    t > 2 + 0.25*ln(k), not t > 2.
    """
    n, rho, breadth = effective_breadth(panel.prices.pct_change(fill_method=None))
    rows = []
    for name, sig in signals.items():
        ic = rank_ic(panel, sig)
        if len(ic) < 24:
            continue
        ls = long_short(panel, sig, frac=frac)
        le, lsp = ls["long_excess"].dropna(), ls["long_short"].dropna()
        ex_ann = float(le.mean() * periods_per_year)
        te_ann = float(le.std() * np.sqrt(periods_per_year))
        rows.append({
            "signal":        name,
            "mean_IC":       round(float(ic.mean()), 4),
            "IC_t":          round(newey_west_t(ic.values), 2),
            "IC_hit_%":      round(float((ic > 0).mean() * 100), 1),
            "long_excess_%": round(ex_ann * 100, 2),
            "excess_t":      round(newey_west_t(le.values), 2),
            "longshort_%":   round(float(lsp.mean() * periods_per_year * 100), 2),
            "longshort_t":   round(newey_west_t(lsp.values), 2),
            "implied_IR":    round(float(ic.mean() * np.sqrt(breadth)), 3),
            "yrs_to_sig":    (round(years_to_significance(ex_ann, te_ann))
                              if ex_ann > 0 else np.inf),
            "periods":       len(ic),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("excess_t", ascending=False).reset_index(drop=True)
    df.attrs["breadth"] = dict(instruments=n, mean_corr=round(rho, 3),
                               effective_bets=round(breadth, 1))
    df.attrs["n_trials"] = len(signals)
    df.attrs["adjusted_t_bar"] = round(2 + 0.25 * np.log(max(1, len(signals))), 2)
    return df


def split_report(panel_cls_kwargs: dict, prices: pd.DataFrame, signals: dict,
                 split_date: str, **kw) -> dict:
    """Same report on search / holdout / full, so a signal has to survive a
    period it was not chosen on. Build the search view first and only look at
    holdout once the choice is made."""
    out = {}
    for label, sl in [("search",  prices.loc[:split_date]),
                      ("holdout", prices.loc[split_date:]),
                      ("full",    prices)]:
        out[label] = report(Panel(sl, **panel_cls_kwargs), signals, **kw)
    return out


# ── standard signal library ───────────────────────────────────────────────

def standard_signals(prices: pd.DataFrame) -> dict:
    """The usual suspects, defined so each reads only data up to its bar."""
    r = prices.pct_change(fill_method=None)
    return {
        "12-1 momentum":      lambda l: prices.iloc[l - 21] / prices.iloc[l - 252] - 1,
        "6-1 momentum":       lambda l: prices.iloc[l - 21] / prices.iloc[l - 126] - 1,
        "1-month reversal":   lambda l: -(prices.iloc[l] / prices.iloc[l - 21] - 1),
        "low volatility":     lambda l: -r.iloc[l - 252:l].std(),
        "risk-adjusted 12-1": lambda l: ((prices.iloc[l - 21] / prices.iloc[l - 252] - 1)
                                         / r.iloc[l - 252:l].std()),
        "dist from 52w high": lambda l: prices.iloc[l] / prices.iloc[l - 252:l].max(),
        "trend vs 200d MA":   lambda l: prices.iloc[l] / prices.iloc[l - 200:l].mean() - 1,
    }


if __name__ == "__main__":
    import pickle
    with open("pipeline_cache.pkl", "rb") as fh:
        px = pickle.load(fh)["prices"]
    p = Panel(px, min_names=10)
    out = report(p, standard_signals(px))
    print(f"breadth: {out.attrs['breadth']}")
    print(f"trials: {out.attrs['n_trials']}  "
          f"multiple-testing bar: |t| > {out.attrs['adjusted_t_bar']}")
    print(out.to_string(index=False))
