"""
refresh_data.py
===============
One-shot helper to (re)build the local CSV cache with FULLY adjusted
(split + dividend) prices from yfinance.

Why
---
The pipeline's auto/csv mode reads data/*.csv. yfinance with auto_adjust=True
returns total-return-adjusted close — the correct series for backtesting. Run
this once while online; afterwards every pipeline run (tuning, backtest, live
prep) reads the cache offline and deterministically.

Usage
-----
    python refresh_data.py                  # full DEFAULT_UNIVERSE (38 tickers)
    python refresh_data.py AAPL MSFT QQQ    # just these
    python refresh_data.py --start 2015-01-01

Notes
-----
* yfinance can rate-limit batch requests; the loader already falls back to
  chunked per-ticker downloads with delays, so a single run usually completes.
  If it returns nothing, wait a few minutes and rerun.
* Writes data/<TICKER>.csv with a single adjusted "Close" column — exactly the
  format the DataLoader expects.
"""

import sys
from data_loader import DataLoader, DEFAULT_UNIVERSE


def main(argv) -> int:
    args   = argv[1:]
    start  = "2015-01-01"
    if "--start" in args:
        i = args.index("--start")
        start = args[i + 1]
        del args[i:i + 2]

    tickers = args if args else DEFAULT_UNIVERSE

    print(f"  Refreshing {len(tickers)} tickers from yfinance "
          f"(adjusted close, from {start}) → data/")
    # mode='yfinance' forces a fresh download and overwrites the cache.
    # pre_filter=False so a transient gap never silently drops a ticker here.
    loader = DataLoader(csv_dir="data", start_date=start, pre_filter=False)
    prices = loader.load_data(tickers, mode="yfinance")

    if prices is None or prices.empty:
        print("  No data returned — likely rate-limited. Wait a few minutes and rerun.")
        return 1

    got     = list(prices.columns)
    missing = [t for t in tickers if t not in got]
    print(f"  ✓ Cached {len(got)}/{len(tickers)} tickers ({len(prices)} rows) to data/")
    if missing:
        print(f"  ✗ Missing ({len(missing)}): {missing}  — rerun to retry just these.")
    return 0 if got else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
