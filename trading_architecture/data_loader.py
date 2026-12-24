"""
data_loader.py
==============
Unified data layer for the quantitative trading system.

Two modes
---------
HISTORICAL (default):
    Loads price data from CSV files or yfinance for backtesting.
    Used during research, walk-forward, and Monte Carlo phases.

LIVE (Interactive Brokers):
    Connects to IBKR TWS or Gateway via ib_insync.
    Paper trading:  host="127.0.0.1", port=7497, clientId=1
    Live trading:   host="127.0.0.1", port=7496, clientId=1
    The ONLY difference between paper and live is the port number.
    All API calls, order types, and response formats are identical.

Switching paper → live
----------------------
Change exactly one value in IBConfig:
    paper_trading = False
That is it. No other code changes required anywhere in the system.

Ticker universe
---------------
The system trades a curated liquid universe across five economic roles:
  1. Broad market indices  (QQQ, SPY, IWM, DIA)
  2. Sector ETFs           (XLK, XLF, XLE, XLV, XLI, XLU, XLP, XLY, XLB, XLRE)
  3. Individual large caps (AAPL, MSFT, NVDA, META, GOOGL, AMZN, JPM, BAC, GS,
                            MS, XOM, CVX, JNJ, UNH, PFE)
  4. Macro / safe haven    (TLT, IEF, SHY, GLD, SLV, UUP)
  5. Volatility proxy      (VXX)

All tickers are S&P 500 / major-index constituents with:
  - Minimum $5M average daily dollar volume
  - Minimum 5 years of clean history
  - Listed on NYSE or NASDAQ
  - No penny stocks, no thin markets

Pre-filter criteria (applied before screener)
---------------------------------------------
  min_price:       $5.00    — eliminates penny stocks
  min_avg_volume:  1_000_000 shares/day — ensures liquidity
  min_history:     504 days (2 years) — minimum for cointegration tests
"""

import os
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List
warnings.filterwarnings("ignore")


# ── Graceful fallbacks ────────────────────────────────────────────────────
try:
    import yfinance as yf
    _YFINANCE = True
except ImportError:
    _YFINANCE = False

try:
    from ib_insync import IB, Stock, util
    _IB = True
except ImportError:
    _IB = False


# ============================================================
#  TICKER UNIVERSE
# ============================================================

# Full curated universe organised by economic role.
# The CorrelationClusterer will automatically group these into
# clusters based on shared economic drivers — you do not need
# to specify pairs manually.

UNIVERSE = {

    # ── Broad market indices ─────────────────────────────────
    "indices": ["QQQ", "SPY", "IWM", "DIA"],

    # ── Sector ETFs (SPDR suite) ─────────────────────────────
    # Cointegrated with each other and the broad market.
    # Ideal for stat arb and cross-sector pairs.
    "sectors": [
        "XLK",   # Technology
        "XLF",   # Financials
        "XLE",   # Energy
        "XLV",   # Healthcare
        "XLI",   # Industrials
        "XLU",   # Utilities
        "XLP",   # Consumer Staples
        "XLY",   # Consumer Discretionary
        "XLB",   # Materials
        "XLRE",  # Real Estate
    ],

    # ── Large cap individuals ────────────────────────────────
    # Grouped by sector for natural pairing.
    "tech":        ["AAPL", "MSFT", "NVDA", "META", "GOOGL", "AMZN"],
    "financials":  ["JPM", "BAC", "GS", "MS"],
    "energy":      ["XOM", "CVX"],
    "healthcare":  ["JNJ", "UNH", "PFE"],

    # ── Macro / safe haven ───────────────────────────────────
    # Bonds at different durations — naturally cointegrated.
    # GLD/SLV pair. UUP as dollar factor.
    "bonds":       ["TLT", "IEF", "SHY"],
    "commodities": ["GLD", "SLV"],
    "fx":          ["UUP"],

    # ── Volatility proxy ─────────────────────────────────────
    # VXX has structural decay — used only by the vol strategy,
    # never for pairs or MR strategies.
    "volatility":  ["VXX"],
}

# Flat list — the default universe fed to the pipeline
DEFAULT_UNIVERSE: List[str] = (
    UNIVERSE["indices"]
    + UNIVERSE["sectors"]
    + UNIVERSE["tech"]
    + UNIVERSE["financials"]
    + UNIVERSE["energy"]
    + UNIVERSE["healthcare"]
    + UNIVERSE["bonds"]
    + UNIVERSE["commodities"]
    + UNIVERSE["fx"]
    + UNIVERSE["volatility"]
)

# Tickers excluded from pairs/MR strategies (structural decay or low liquidity)
PAIRS_EXCLUDED: List[str] = ["VXX", "UUP", "SLV"]


# ============================================================
#  INTERACTIVE BROKERS CONFIG
# ============================================================

@dataclass
class IBConfig:
    """
    Configuration for Interactive Brokers connection.

    Paper trading → Live trading: change paper_trading = False.
    Nothing else changes. The API is identical on both ports.
    """
    paper_trading: bool  = True         # True = paper, False = live
    host:          str   = "127.0.0.1"  # TWS/Gateway host (almost always localhost)
    client_id:     int   = 1            # Client ID — must be unique per connection

    # TWS ports: paper=7497, live=7496
    # Gateway ports: paper=4002, live=4001
    use_gateway:   bool  = False        # True = IB Gateway, False = TWS

    timeout:       int   = 10           # Connection timeout in seconds
    readonly:      bool  = True         # Read-only mode for data fetching

    @property
    def port(self) -> int:
        if self.use_gateway:
            return 4002 if self.paper_trading else 4001
        return 7497 if self.paper_trading else 7496

    @property
    def mode_label(self) -> str:
        return "PAPER" if self.paper_trading else "LIVE"


# ============================================================
#  PRE-FILTER
# ============================================================

class UniversePreFilter:
    """
    Filters the raw universe before the screener runs.

    Applied criteria
    ----------------
    1. Minimum price:   eliminates penny stocks whose price series
                        is too noisy for cointegration testing.
    2. Minimum volume:  ensures the asset can be traded at reasonable
                        size without moving the market.
    3. Minimum history: cointegration tests require sufficient data.
                        The ADF test loses power below ~100 observations.
                        OU half-life estimation needs at least 126.

    Returns the filtered price DataFrame and a report of what was removed.
    """

    def __init__(self,
                 min_price:      float = 5.0,
                 min_avg_volume: int   = 1_000_000,
                 min_history:    int   = 504):
        self.min_price      = min_price
        self.min_avg_volume = min_avg_volume
        self.min_history    = min_history

    def filter(self, prices: pd.DataFrame,
               volumes: Optional[pd.DataFrame] = None) -> tuple:
        """
        Parameters
        ----------
        prices  : DataFrame of daily closing prices
        volumes : Optional DataFrame of daily volumes (same shape as prices)

        Returns
        -------
        (filtered_prices, removed_report)
        """
        tickers = prices.columns.tolist()
        removed = {}
        keep    = []

        for t in tickers:
            series = prices[t].dropna()

            # History check
            if len(series) < self.min_history:
                removed[t] = f"Insufficient history ({len(series)} days < {self.min_history})"
                continue

            # Price check
            last_price = float(series.iloc[-1])
            if last_price < self.min_price:
                removed[t] = f"Price too low (${last_price:.2f} < ${self.min_price})"
                continue

            # Volume check (if volumes provided)
            if volumes is not None and t in volumes.columns:
                avg_vol = float(volumes[t].tail(63).mean())
                if avg_vol < self.min_avg_volume:
                    removed[t] = f"Avg volume too low ({avg_vol:,.0f} < {self.min_avg_volume:,})"
                    continue

            keep.append(t)

        filtered = prices[keep]

        if removed:
            print(f"  [PreFilter] Removed {len(removed)}/{len(tickers)} tickers:")
            for t, reason in removed.items():
                print(f"    {t}: {reason}")

        print(f"  [PreFilter] {len(keep)} tickers passed filters")
        return filtered, removed


# ============================================================
#  DATA LOADER
# ============================================================

class DataLoader:
    """
    Unified data layer supporting three sources:

    1. CSV files (current default — for backtesting on local data)
    2. yfinance  (automatic download if CSVs not present)
    3. Interactive Brokers live feed (when ib_insync is installed
       and TWS/Gateway is running)

    Source priority
    ---------------
    If csv_dir contains data for the requested tickers: use CSV.
    Else if yfinance is installed: download and cache.
    Else if IB is configured and available: use live feed.
    Else: raise DataUnavailableError.

    Usage
    -----
    loader = DataLoader()
    prices = loader.load_data()                    # full universe
    prices = loader.load_data(["AAPL", "MSFT"])   # subset
    prices = loader.load_data(mode="live")         # IB live feed
    """

    def __init__(self,
                 csv_dir:    str      = "data",
                 ib_config:  IBConfig = None,
                 start_date: str      = "2018-01-01",
                 end_date:   str      = None,
                 pre_filter: bool     = True):
        self.csv_dir    = csv_dir
        self.ib_config  = ib_config or IBConfig()
        self.start_date = start_date
        self.end_date   = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        self.pre_filter = pre_filter
        self._pre_filter = UniversePreFilter()

    # ── Public interface ──────────────────────────────────────────────────

    def load_data(self,
                  tickers: Optional[List[str]] = None,
                  mode:    str = "auto") -> pd.DataFrame:
        """
        Load price data for the given tickers.

        Parameters
        ----------
        tickers : List of ticker strings. Defaults to DEFAULT_UNIVERSE.
        mode    : "auto" | "csv" | "yfinance" | "live"
                  "auto" tries CSV first, then yfinance, then raises.

        Returns
        -------
        pd.DataFrame  rows=dates, cols=tickers, values=adjusted close prices
        """
        if tickers is None:
            tickers = DEFAULT_UNIVERSE

        print(f"\n  [DataLoader] Loading {len(tickers)} tickers "
              f"({self.start_date} → {self.end_date})")

        if mode == "live":
            return self._load_ib_live(tickers)
        elif mode == "csv":
            return self._load_csv(tickers)
        elif mode == "yfinance":
            return self._load_yfinance(tickers)
        else:
            return self._load_auto(tickers)

    def get_ib_connection_status(self) -> dict:
        """Check if IB is reachable before attempting a live load."""
        if not _IB:
            return {"connected": False, "reason": "ib_insync not installed — pip install ib_insync"}
        try:
            ib   = IB()
            cfg  = self.ib_config
            ib.connect(cfg.host, cfg.port, clientId=cfg.client_id + 99,
                       timeout=3, readonly=True)
            ib.disconnect()
            return {"connected": True, "mode": cfg.mode_label, "port": cfg.port}
        except Exception as e:
            return {"connected": False, "reason": str(e), "port": self.ib_config.port}

    # ── Private loaders ───────────────────────────────────────────────────

    def _load_auto(self, tickers: List[str]) -> pd.DataFrame:
        """Try CSV → yfinance → error."""
        csv_data = self._load_csv(tickers, silent_missing=True)
        if csv_data is not None and not csv_data.empty:
            missing = [t for t in tickers if t not in csv_data.columns]
            if not missing:
                return self._apply_prefilter(csv_data)
            # Partial CSV coverage — supplement with yfinance for missing
            if _YFINANCE and missing:
                print(f"  [DataLoader] Fetching {len(missing)} missing tickers via yfinance")
                yf_data = self._load_yfinance(missing, silent=True)
                if yf_data is not None and not yf_data.empty:
                    combined = pd.concat([csv_data, yf_data], axis=1)
                    combined = combined.loc[:, ~combined.columns.duplicated()]
                    return self._apply_prefilter(combined)
            return self._apply_prefilter(csv_data)

        # No CSV at all — try yfinance
        if _YFINANCE:
            print("  [DataLoader] No CSV data found — downloading via yfinance")
            yf_data = self._load_yfinance(tickers)
            if yf_data is not None and not yf_data.empty:
                return self._apply_prefilter(yf_data)

        raise RuntimeError(
            "No data available. Options:\n"
            "  1. Place CSV files in the 'data/' directory\n"
            "  2. Install yfinance:  pip install yfinance\n"
            "  3. Connect to IB TWS and use mode='live'"
        )

    def _load_csv(self, tickers: List[str],
                  silent_missing: bool = False) -> Optional[pd.DataFrame]:
        """
        Load from CSV files in csv_dir.
        Expected format: one CSV per ticker, named TICKER.csv
        Columns: Date (index) + a close column.

        Robust to common export formats: the close column may be named
        "Adj Close", "Close", "Close/Last", "price" etc.; values may carry
        "$" / thousands separators; dates may be MM/DD/YYYY; rows may be in
        descending order. For already-clean numeric/ascending files this is a
        no-op, so previously cached data parses bit-identically.

        NOTE: prices should be SPLIT/DIVIDEND ADJUSTED. Raw exchange "Close/Last"
        exports are unadjusted — usable as a quick source but they distort
        backtest returns across splits. The yfinance path uses adjusted close.
        """
        frames = {}
        # Order matters: prefer adjusted close, then plain/last close.
        candidates = ["Adj Close", "adj_close", "Close", "close",
                      "Close/Last", "close/last", "price", "Price"]

        for t in tickers:
            path = os.path.join(self.csv_dir, f"{t}.csv")
            if not os.path.exists(path):
                if not silent_missing:
                    print(f"  [DataLoader] Missing CSV: {path}")
                continue
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                col = next((c for c in candidates if c in df.columns), None)
                if col is None:
                    if not silent_missing:
                        print(f"  [DataLoader] No close column in {path} "
                              f"(have {list(df.columns)})")
                    continue

                series = df[col]
                # Coerce only if needed — strip "$" / "," from string exports.
                # Skip entirely for already-numeric data so values are untouched.
                if not pd.api.types.is_numeric_dtype(series):
                    series = pd.to_numeric(
                        series.astype(str).str.replace(r"[$,]", "", regex=True),
                        errors="coerce",
                    )

                series = series.rename(t)
                # Ensure chronological order for label slicing below; no-op if
                # the file is already ascending.
                if not series.index.is_monotonic_increasing:
                    series = series.sort_index()

                frames[t] = series
            except Exception as e:
                print(f"  [DataLoader] Error reading {path}: {e}")

        if not frames:
            return None

        prices = pd.concat(frames, axis=1)
        prices = prices.loc[self.start_date:self.end_date]
        prices = prices.dropna(how="all")
        print(f"  [DataLoader] Loaded {len(frames)} tickers from CSV "
              f"({len(prices)} trading days)")
        return prices

    def _load_yfinance(self, tickers: List[str],
                       silent: bool = False) -> Optional[pd.DataFrame]:
        """
        Download adjusted close prices from Yahoo Finance.

        Uses yf.download() for the full batch first — this is a single
        HTTP request and avoids the per-ticker rate limiting that triggers
        when calling yf.Ticker().history() in a rapid loop.

        Falls back to chunked per-ticker downloads with delays if the
        batch request fails or returns incomplete data.

        Caches all downloaded data to csv_dir so subsequent runs read
        locally and never hit the network again.
        """
        import time

        if not _YFINANCE:
            if not silent:
                print("  [DataLoader] yfinance not installed — pip install yfinance")
            return None

        os.makedirs(self.csv_dir, exist_ok=True)

        # ── Attempt 1: batch download (single request, no rate limiting) ──
        if not silent:
            print(f"  [DataLoader] Batch downloading {len(tickers)} tickers from Yahoo Finance...")

        try:
            raw = yf.download(
                tickers     = tickers,
                start       = self.start_date,
                end         = self.end_date,
                auto_adjust = True,
                progress    = False,
                threads     = True,
            )

            # yf.download returns MultiIndex cols when multiple tickers
            if isinstance(raw.columns, pd.MultiIndex):
                if "Close" in raw.columns.get_level_values(0):
                    prices_batch = raw["Close"]
                elif "Adj Close" in raw.columns.get_level_values(0):
                    prices_batch = raw["Adj Close"]
                else:
                    prices_batch = None
            else:
                # Single ticker — flat columns
                col = "Close" if "Close" in raw.columns else "Adj Close"
                prices_batch = raw[[col]].rename(columns={col: tickers[0]}) if col in raw.columns else None

            if prices_batch is not None and not prices_batch.empty:
                prices_batch.index = pd.to_datetime(prices_batch.index).tz_localize(None)
                prices_batch = prices_batch.loc[self.start_date:self.end_date]

                # Find which tickers came back with real data
                got      = [t for t in tickers if t in prices_batch.columns
                            and prices_batch[t].dropna().shape[0] > 0]
                missing  = [t for t in tickers if t not in got]

                if got:
                    # Cache each ticker to CSV
                    for t in got:
                        cache_path = os.path.join(self.csv_dir, f"{t}.csv")
                        prices_batch[t].dropna().to_frame(name="Close").to_csv(cache_path)

                    if not silent:
                        print(f"  [DataLoader] Batch download: {len(got)} tickers OK"
                              + (f", {len(missing)} missing" if missing else ""))

                    # If everything came back, return immediately
                    if not missing:
                        prices_batch = prices_batch.dropna(how="all")
                        return prices_batch[got]

                    # Partial — supplement missing tickers with chunked fallback below
                    tickers = missing

        except Exception as e:
            if not silent:
                print(f"  [DataLoader] Batch download failed ({e}) — "
                      f"falling back to per-ticker download with delays")
            prices_batch = None

        # ── Attempt 2: per-ticker with delay (rate-limit safe) ────────────
        # Fetches tickers in chunks of 5 with a 2-second pause between
        # chunks. Slow (~72 seconds for 36 tickers) but reliable.
        if not silent and tickers:
            print(f"  [DataLoader] Per-ticker fallback for {len(tickers)} tickers "
                  f"(~{len(tickers) * 2} seconds)...")

        frames  = {}
        failed  = []
        chunk_size = 5

        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i:i + chunk_size]
            for t in chunk:
                try:
                    ticker_obj = yf.Ticker(t)
                    hist = ticker_obj.history(
                        start       = self.start_date,
                        end         = self.end_date,
                        auto_adjust = True,
                    )
                    if hist.empty or "Close" not in hist.columns:
                        failed.append(t)
                        continue

                    series = hist["Close"].rename(t)
                    series.index = pd.to_datetime(series.index).tz_localize(None)
                    frames[t] = series

                    cache_path = os.path.join(self.csv_dir, f"{t}.csv")
                    series.to_frame(name="Close").to_csv(cache_path)

                except Exception as e:
                    failed.append(t)
                    if not silent:
                        print(f"  [DataLoader] Failed to fetch {t}: {e}")

            # Pause between chunks to respect rate limits
            if i + chunk_size < len(tickers):
                time.sleep(2)

        if failed and not silent:
            print(f"  [DataLoader] Could not fetch after retry: {failed}")

        # ── Merge batch results + per-ticker fallback results ─────────────
        all_frames = {}

        # Add batch results (tickers not in the fallback list)
        if prices_batch is not None:
            already_got = [t for t in prices_batch.columns
                           if prices_batch[t].dropna().shape[0] > 0
                           and t not in tickers]  # tickers = remaining missing list
            for t in already_got:
                all_frames[t] = prices_batch[t]

        # Add per-ticker fallback results
        all_frames.update(frames)

        if not all_frames:
            return None

        prices = pd.concat(all_frames, axis=1)
        prices = prices.loc[self.start_date:self.end_date]
        prices = prices.dropna(how="all")

        if not silent:
            print(f"  [DataLoader] Total: {len(all_frames)} tickers loaded "
                  f"({len(prices)} trading days)")
        return prices

    def _load_ib_live(self, tickers: List[str]) -> pd.DataFrame:
        """
        Load historical daily bars from Interactive Brokers.

        Paper trading:  ib_config.paper_trading = True  (port 7497)
        Live trading:   ib_config.paper_trading = False (port 7496)

        Pacing
        ------
        IB enforces a pacing rule: approximately 60 historical data
        requests per 10 minutes. At 36 tickers this is well within
        limits, but a short delay between requests prevents IB from
        throttling the connection mid-download.

        Caching
        -------
        Each ticker is cached to csv_dir after download. On the next
        run, cached tickers are loaded from disk and only genuinely
        missing tickers are fetched from IB. This means:
          - First run:  all tickers fetched from IB (~60-90 seconds)
          - Subsequent: reads from CSV cache (< 1 second)

        To force a fresh download: delete the data/ directory and rerun.

        Requires TWS or IB Gateway to be running and authenticated.
        Install: pip install ib_insync
        """
        import time

        if not _IB:
            raise RuntimeError(
                "ib_insync not installed.\n"
                "Install with: pip install ib_insync\n"
                "Then ensure TWS or IB Gateway is running and you are logged in."
            )

        cfg = self.ib_config
        os.makedirs(self.csv_dir, exist_ok=True)

        # ── Load any tickers already cached from a previous run ───────────
        cached_frames = {}
        to_fetch      = []

        for t in tickers:
            cache_path = os.path.join(self.csv_dir, f"{t}.csv")
            if os.path.exists(cache_path):
                try:
                    df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                    col = next((c for c in ["Close","close","Adj Close"] if c in df.columns), None)
                    if col:
                        cached_frames[t] = df[col].rename(t)
                        continue
                except Exception:
                    pass
            to_fetch.append(t)

        if cached_frames and not to_fetch:
            print(f"  [DataLoader] All {len(tickers)} tickers loaded from cache")
            prices = pd.concat(cached_frames, axis=1)
            prices = prices.loc[self.start_date:self.end_date]
            return self._apply_prefilter(prices.dropna(how="all"))

        if cached_frames:
            print(f"  [DataLoader] {len(cached_frames)} tickers from cache, "
                  f"fetching {len(to_fetch)} from IB {cfg.mode_label}...")
        else:
            print(f"  [DataLoader] Connecting to IB {cfg.mode_label} "
                  f"(host={cfg.host}, port={cfg.port})")
            print(f"  [DataLoader] Fetching {len(to_fetch)} tickers "
                  f"(first run — will cache for future runs)...")

        ib = IB()
        try:
            ib.connect(
                cfg.host, cfg.port,
                clientId = cfg.client_id,
                timeout  = cfg.timeout,
                readonly = cfg.readonly,
            )
            print(f"  [DataLoader] Connected to IB ({cfg.mode_label})")

            fetched = {}
            failed  = []

            for i, t in enumerate(to_fetch):
                try:
                    contract = Stock(t, "SMART", "USD")
                    ib.qualifyContracts(contract)

                    # Calculate duration from start_date to today
                    start_dt  = pd.Timestamp(self.start_date)
                    days_back = (pd.Timestamp.today() - start_dt).days
                    # IB duration strings: "N D" for days, "N Y" for years
                    years_back = max(1, round(days_back / 365))
                    duration   = f"{min(years_back, 10)} Y"

                    bars = ib.reqHistoricalData(
                        contract,
                        endDateTime    = "",
                        durationStr    = duration,
                        barSizeSetting = "1 day",
                        whatToShow     = "ADJUSTED_LAST",
                        useRTH         = True,
                        formatDate     = 1,
                    )

                    if bars:
                        df = util.df(bars)[["date", "close"]].set_index("date")
                        df.index = pd.to_datetime(df.index)
                        series = df["close"].rename(t)
                        fetched[t] = series

                        # Cache to disk
                        cache_path = os.path.join(self.csv_dir, f"{t}.csv")
                        series.to_frame(name="Close").to_csv(cache_path)

                        print(f"  [DataLoader] ✓ {t} ({len(bars)} bars)")
                    else:
                        failed.append(t)
                        print(f"  [DataLoader] ✗ {t} — no data returned")

                except Exception as e:
                    failed.append(t)
                    print(f"  [DataLoader] ✗ {t} — {e}")

                # IB pacing: pause between requests to avoid throttling
                # 0.5s per request = well within the 60/10min limit
                if i < len(to_fetch) - 1:
                    time.sleep(0.5)

            if failed:
                print(f"  [DataLoader] Could not fetch: {failed}")

            # Merge cached + freshly fetched
            all_frames = {**cached_frames, **fetched}

            if not all_frames:
                raise RuntimeError(
                    "No data returned from IB.\n"
                    "Check that:\n"
                    "  1. TWS or IB Gateway is running\n"
                    "  2. You are logged into your paper trading account\n"
                    f"  3. API connections are enabled in TWS (port {cfg.port})\n"
                    "  4. 'Allow connections from localhost only' is enabled in TWS settings"
                )

            prices = pd.concat(all_frames, axis=1)
            prices = prices.loc[self.start_date:self.end_date]
            prices = prices.dropna(how="all")

            print(f"  [DataLoader] {len(all_frames)} tickers ready "
                  f"({len(prices)} trading days, mode: {cfg.mode_label})")
            return self._apply_prefilter(prices)

        except ConnectionRefusedError:
            raise RuntimeError(
                f"IB connection refused on port {cfg.port}.\n"
                f"Ensure TWS is running and API is enabled:\n"
                f"  TWS → Edit → Global Configuration → API → Settings\n"
                f"  Enable 'ActiveX and Socket Clients'\n"
                f"  Socket port: {cfg.port}"
            )
        finally:
            if ib.isConnected():
                ib.disconnect()

    def _apply_prefilter(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Apply pre-filter if enabled, then align to the common start date.
        Always returns a DataFrame."""
        if prices.empty:
            return prices
        if self.pre_filter:
            prices, _ = self._pre_filter.filter(prices)

        # Align the frame to the first date on which EVERY surviving ticker
        # trades. A series that begins later than the frame (e.g. VXX starts
        # 2018-01-25 on Yahoo) otherwise leaves leading NaNs that crash the
        # downstream OLS/coint calls ("exog contains inf or nans"). No-op when
        # all series already span the full frame; interior gaps are left
        # untouched so genuine data problems still fail loudly.
        if not prices.empty:
            starts = [s for s in (prices[c].first_valid_index()
                                  for c in prices.columns) if s is not None]
            if starts:
                common_start = max(starts)
                if common_start > prices.index[0]:
                    print(f"  [DataLoader] Aligned start to {common_start.date()} "
                          f"(latest first-trade date in universe)")
                    prices = prices.loc[common_start:]
        return prices
