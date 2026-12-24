"""
tune.py
=======
Focused walk-forward tuning runner. Loads prices and runs the walk-forward
optimiser across every strategy in config.WFO_GRIDS, then prints the
out-of-sample-validated recommended parameters per strategy.

Much faster than the full pipeline (data + WFO only, no Wave A/B/C/D), so it is
the tool to use for iterative tuning. The recommended params are REPORTED, not
auto-applied (the WFO loop is intentionally open) — copy the ones you trust into
config.py.

Usage
-----
    python tune.py                       # full universe from data/ cache
    python tune.py AAPL MSFT QQQ TLT      # a subset
    python tune.py --relaxed             # show best params even if quality
                                         #   gates reject them (inspection only)
    python tune.py --csv-dir data        # choose the data source dir

Workflow for a real tuning pass
-------------------------------
    1. python refresh_data.py            # cache the full adjusted universe
    2. python tune.py                     # validated params per strategy
    3. paste params you trust into config.py
"""

import sys, functools
for _s in ("stdout", "stderr"):
    try: getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

from data_loader import DataLoader, DEFAULT_UNIVERSE
from backtest_engine import BacktestEngine, BacktestParams
from walk_forward_optimiser import WalkForwardOptimiser, WalkForwardParams
from expanded_mean_reversion import ExpandedMeanReversionStrategy, ExpandedMRParams
from momentum_strategy import MomentumStrategy, MomentumParams
import config

# strategy name → (factory class, base params) — mirrors main.run_walk_forward
REGISTRY = {
    "expanded_mr": (ExpandedMeanReversionStrategy, ExpandedMRParams),
    "momentum":    (MomentumStrategy,              MomentumParams),
}


def _grid_param_names(params_obj, grid):
    """Recommended-param subset that's in the grid, for compact display."""
    out = {}
    for k in grid:
        if hasattr(params_obj, k):
            out[k] = getattr(params_obj, k)
    return out


def run_tuning(prices, relaxed=False):
    bt = BacktestParams(**config.BACKTEST)
    backtest_factory = functools.partial(BacktestEngine, bt)
    is_days  = min(252, max(120, len(prices) // 3))
    oos_days = min(63,  max(20,  len(prices) // 10))

    shared = dict(config.WALK_FORWARD)
    if relaxed:
        shared.update(min_trades=0, min_sharpe=-1e9, min_win_rate=0.0)

    rows = []
    for name, grid in config.WFO_GRIDS.items():
        if name not in REGISTRY:
            continue
        cls, params_cls = REGISTRY[name]
        wf = WalkForwardParams(in_sample_days=is_days, out_sample_days=oos_days,
                               param_grid=dict(grid), **shared)
        res = WalkForwardOptimiser(wf).run(
            prices=prices, base_params=params_cls(),
            strategy_factory=cls, backtest_factory=backtest_factory,
            ticker=prices.columns[0],
        )
        rec = res.get("recommended_params")
        rec_disp = _grid_param_names(rec, grid) if rec is not None else None
        rows.append({
            "strategy":   name,
            "n_windows":  res.get("n_windows", 0),
            "avg_eff":    res.get("avg_efficiency", 0.0),
            "pass_rate":  res.get("pass_rate", 0.0),
            "recommend":  rec_disp,
        })
    return rows


def main(argv):
    args     = argv[1:]
    relaxed  = "--relaxed" in args
    if relaxed: args.remove("--relaxed")
    csv_dir  = config.DATA["csv_dir"]
    if "--csv-dir" in args:
        i = args.index("--csv-dir"); csv_dir = args[i + 1]; del args[i:i + 2]
    tickers  = args if args else DEFAULT_UNIVERSE

    # Tuning reads the cached prices (populated by the pipeline's IB/yf fetch),
    # so "auto" is used here — no Gateway needed just to iterate on params.
    loader = DataLoader(csv_dir=csv_dir, start_date=config.DATA["start_date"], pre_filter=True)
    prices = loader.load_data(tickers, mode="auto")
    if prices is None or prices.empty:
        print("  No price data. Run refresh_data.py first (needs network).")
        return 1

    print(f"\n  Walk-forward tuning on {len(prices.columns)} tickers, "
          f"{len(prices)} rows{'  [RELAXED gates]' if relaxed else ''}\n")
    rows = run_tuning(prices, relaxed=relaxed)

    print(f"  {'strategy':<14}{'windows':>8}{'avg_eff':>9}{'pass_rate':>11}   recommended")
    print("  " + "-" * 78)
    for r in rows:
        rec = r["recommend"]
        if not r["n_windows"]:
            rec_s = "— insufficient data / no params cleared the quality gates"
        elif rec:
            rec_s = "  ".join(f"{k}={v}" for k, v in rec.items())
        else:
            rec_s = "—"
        print(f"  {r['strategy']:<14}{r['n_windows']:>8}{r['avg_eff']:>9.3f}"
              f"{r['pass_rate']:>10.0%}   {rec_s}")
    print("\n  Recommended params are REPORTED, not applied — paste trusted ones into config.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
