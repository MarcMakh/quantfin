"""
refresh_data_ib.py
==================
One-shot helper to (re)build the local CSV cache with fresh, split/dividend
adjusted bars from **Interactive Brokers Gateway** — the IB counterpart of
refresh_data.py (which uses yfinance).

Why a separate file
-------------------
The DataLoader's live path is cache-first: ``load_data(mode="live")`` only hits
IB for tickers it can't already find in ``data/``. To force a genuinely fresh
pull without deleting your working cache in place, this fetches into a *temp*
directory (empty → loader fetches everything from IB) and then **atomically
swaps** each fresh CSV into ``data/``. If Gateway is unreachable, ``data/`` is
left untouched and the script exits non-zero.

Usage
-----
    python refresh_data_ib.py                  # full DEFAULT_UNIVERSE
    python refresh_data_ib.py AAPL MSFT QQQ    # just these

Needs IB Gateway running with API access (see config.IB) and ``ib_insync``
installed.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import config
from data_loader import DataLoader, IBConfig, DEFAULT_UNIVERSE

DATA_DIR = Path(__file__).resolve().parent / "data"


def main(argv: list[str]) -> int:
    tickers = argv[1:] or DEFAULT_UNIVERSE
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  Refreshing {len(tickers)} tickers from IB Gateway "
          f"(adjusted, from {config.DATA['start_date']}) → data/")

    # Fetch into an empty temp dir so the cache check finds nothing and the
    # loader pulls every ticker fresh from IB.
    with tempfile.TemporaryDirectory(prefix="ib_refresh_") as tmp:
        loader = DataLoader(
            csv_dir    = tmp,
            ib_config  = IBConfig(**config.IB),
            start_date = config.DATA["start_date"],
            pre_filter = False,           # never silently drop a ticker on a gap
        )
        try:
            prices = loader.load_data(tickers, mode="live")
        except Exception as e:            # noqa: BLE001 — Gateway down, auth, etc.
            print(f"  ✗ IB fetch failed ({e}) — is Gateway running with API enabled? "
                  f"data/ left unchanged.")
            return 1

        if prices is None or prices.empty:
            print("  ✗ No data returned from IB — data/ left unchanged.")
            return 1

        # Atomically swap each freshly-written CSV into data/.
        swapped = 0
        for name in os.listdir(tmp):
            if name.lower().endswith(".csv"):
                os.replace(os.path.join(tmp, name), DATA_DIR / name)
                swapped += 1

    got     = list(prices.columns)
    missing = [t for t in tickers if t not in got]
    print(f"  ✓ Refreshed {swapped} CSVs ({len(got)}/{len(tickers)} tickers, "
          f"{len(prices)} rows) → data/")
    if missing:
        print(f"  ✗ Missing ({len(missing)}): {missing}  — rerun to retry just these.")
    return 0 if got else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
