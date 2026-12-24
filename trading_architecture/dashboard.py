"""
Quantitative Trading System — Interactive Dashboard
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import sys

# ── asyncio event loop guard (must precede any ib_insync import) ──────────
# The Live Broker tab lazily imports ib_insync, which pulls in eventkit; that
# calls asyncio.get_event_loop() at IMPORT time. Streamlit runs the script in
# a worker thread with no event loop, so the import would raise "There is no
# current event loop in thread 'ScriptRunner.scriptThread'". Ensure a loop
# exists in this thread first — harmless when one already does.
import asyncio
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title  = "Quant Trading System",
    page_icon   = "📈",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Colour palette — matched to the delivery-engine app family ────────
# (Same language as AIDeliverySystem/PowerBI/Engineering: dark #171b22 bg,
#  #4ea1ff accent, violet/teal/amber/rose/green secondaries, Segoe UI.)
BLUE       = "#2a5b96"
MID_BLUE   = "#4ea1ff"   # ACCENT
LIGHT_BLUE = "#cfe3ff"
GREEN      = "#5fd38d"
RED        = "#f2789b"   # ROSE — negative/flags in the delivery palette
AMBER      = "#f2b84b"
GREY       = "#98a2b3"   # MUTED
VIOLET     = "#b48cf2"
TEAL       = "#3fd0c4"
PALETTE    = (MID_BLUE, VIOLET, TEAL, AMBER, RED, GREEN)

REGIME_COLOURS = {
    "mean_reverting": MID_BLUE,
    "MEAN_REVERTING": MID_BLUE,
    "trending":       GREEN,
    "TRENDING":       GREEN,
    "high_vol":       RED,
    "HIGH_VOL":       RED,
    "low_vol":        AMBER,
    "LOW_VOL":        AMBER,
    "unknown":        GREY,
    "UNKNOWN":        GREY,
}

# ── CSS — delivery-engine look (dark, colorful-but-professional) ──────
st.markdown("""
<style>
/* ── typography: Segoe UI like the delivery apps ──────────────────── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    font-family: 'Segoe UI', 'Segoe UI Variable', sans-serif;
}

/* ── header + thin multi-colour palette strip (the family signature) ─ */
.dz-header { font-size: 30px; font-weight: 700; color: #e7e9ee;
             padding-top: 2px; }
.dz-dot    { color: #4ea1ff; margin-right: 10px; }
.dz-strip  { height: 3px; border-radius: 2px; margin: 8px 0 4px 0;
    background: linear-gradient(90deg,
        #4ea1ff 0 16.66%, #b48cf2 16.66% 33.33%, #3fd0c4 33.33% 50%,
        #f2b84b 50% 66.66%, #f2789b 66.66% 83.33%, #5fd38d 83.33% 100%); }

/* ── colour-tagged sidebar section headers (one accent per area) ───── */
.side-h { font-size: 15px; font-weight: 700; letter-spacing: .3px;
          margin: 2px 0 6px 0; }
.side-blue   { color: #4ea1ff; }
.side-violet { color: #b48cf2; }
.side-teal   { color: #3fd0c4; }
.side-amber  { color: #f2b84b; }

/* ── custom metric cards: lift + accent glow on hover ─────────────── */
.metric-card {
    background: #1f242e;
    border: 1px solid #2e3542;
    border-radius: 10px;
    padding: 16px 20px;
    border-left: 4px solid #4ea1ff;
    margin-bottom: 8px;
    transition: transform .18s ease, box-shadow .18s ease,
                border-left-color .18s ease, background .18s ease;
    cursor: default;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 26px rgba(78,161,255,.30);
    border-left-color: #73b6ff;
    background: #2b323e;
}
.metric-title { color: #98a2b3; font-size: 12px; font-weight: 600;
                letter-spacing: 1px; text-transform: uppercase;
                transition: color .18s ease; }
.metric-card:hover .metric-title { color: #73b6ff; }
.metric-value { color: #e7e9ee; font-size: 28px; font-weight: 700; margin-top: 4px; }
.metric-value.positive { color: #5fd38d; }
.metric-value.negative { color: #f2789b; }
/* section headers: teal, like the delivery apps' h3 convention */
.section-header {
    font-size: 18px; font-weight: 700; color: #3fd0c4;
    border-bottom: 2px solid #2e3542;
    padding-bottom: 6px; margin-bottom: 16px;
    transition: color .18s ease, border-color .18s ease, letter-spacing .18s ease;
}
.section-header:hover { color: #73b6ff; border-color: #4ea1ff; letter-spacing: .5px; }

/* ── native st.metric widgets: card look + hover ──────────────────── */
[data-testid="stMetric"] {
    background: #1f242e;
    border: 1px solid #2e3542;
    border-radius: 10px;
    padding: 14px 18px;
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: #73b6ff;
    box-shadow: 0 6px 22px rgba(78,161,255,.28);
}

/* ── buttons: glow + nudge ────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px;
    border: 1px solid #4ea1ff;
    transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px) scale(1.02);
    border-color: #73b6ff;
    color: #73b6ff;
    box-shadow: 0 4px 18px rgba(78,161,255,.32);
}

/* ── dataframes / tables: glow border on hover, row highlight ─────── */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 10px;
    transition: box-shadow .18s ease, transform .18s ease;
}
[data-testid="stDataFrame"]:hover, [data-testid="stTable"]:hover {
    box-shadow: 0 6px 24px rgba(180,140,242,.28);   /* violet */
}
[data-testid="stTable"] tbody tr { transition: background .15s ease; }
[data-testid="stTable"] tbody tr:hover { background: rgba(78,161,255,.12) !important; }

/* ── plotly charts: subtle lift ──────────────────────────────────── */
[data-testid="stPlotlyChart"] {
    border-radius: 10px;
    transition: transform .18s ease, box-shadow .18s ease;
}
[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 28px rgba(180,140,242,.22);   /* violet */
}

/* ── expanders: highlight border on hover ────────────────────────── */
[data-testid="stExpander"] {
    border-radius: 10px;
    transition: box-shadow .18s ease, border-color .18s ease;
}
[data-testid="stExpander"]:hover {
    box-shadow: 0 4px 18px rgba(78,161,255,.22);    /* accent */
}
[data-testid="stExpander"] summary:hover { color: #73b6ff !important; }

/* ── tabs: animated underline + colour on hover ──────────────────── */
button[data-baseweb="tab"] { transition: color .18s ease; }
button[data-baseweb="tab"]:hover { color: #73b6ff !important; }
button[data-baseweb="tab"]:hover [data-testid="stMarkdownContainer"] p { color: #73b6ff !important; }

/* ── sidebar nav items ───────────────────────────────────────────── */
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stSelectbox { transition: all .15s ease; }
[data-testid="stSidebar"] .stRadio label:hover { color: #73b6ff; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  CACHED PIPELINE RUNNERS
# ══════════════════════════════════════════════════════════

CACHE_FILE = "pipeline_cache.pkl"

@st.cache_data(show_spinner=False)
def _load_cache_file(mtime):
    import pickle
    with open(CACHE_FILE, "rb") as f:
        return pickle.load(f)

def load_cache():
    """Load the pipeline_cache.pkl written by main.py.

    Keyed on the file's mtime: widget interactions reuse the cached copy, and
    a pipeline rewrite (new mtime) forces a fresh read — so live-refresh mode
    still picks up new runs immediately. st.cache_data hands back a fresh
    copy per call, matching the mutation semantics of an uncached load.
    """
    return _load_cache_file(os.path.getmtime(CACHE_FILE))

def cache_ready():
    return os.path.exists(CACHE_FILE)

def cache_age():
    import datetime
    mtime = os.path.getmtime(CACHE_FILE)
    age   = datetime.datetime.now() - datetime.datetime.fromtimestamp(mtime)
    mins  = int(age.total_seconds() / 60)
    return f"{mins}m ago" if mins > 0 else "just now"

def df_show(data, key, **kwargs):
    """Project-standard table with selection UX: click the row marker at the
    far left to select the whole row (checkboxes appear on hover); click any
    cell to select just that cell; click a column header to select the
    column. Selections are visual/copy aids — they don't change any logic.
    on_select requires a unique key per table."""
    kwargs.setdefault("width", "stretch")
    return st.dataframe(data, key=key, on_select="rerun",
                        selection_mode=("multi-row", "multi-column"), **kwargs)


def gateway_exe():
    """Newest installed IB Gateway executable (version dirs like 1047)."""
    import glob
    hits = glob.glob(r"C:\Jts\ibgateway\*\ibgateway.exe")
    return max(hits) if hits else None


def gateway_version_label(exe: str) -> str:
    d = os.path.basename(os.path.dirname(exe))
    return f"{d[:2]}.{d[2:]}" if d.isdigit() and len(d) == 4 else d


@st.cache_data(ttl=5, show_spinner=False)
def gateway_status() -> bool:
    """True when the IB Gateway API socket is reachable. The API port only
    listens once Gateway is running AND logged in, so an open port 4002 is a
    reliable 'authenticated and active' signal. Cached 5s so widget clicks
    don't re-pay the connect timeout while Gateway is down."""
    import socket
    s = socket.socket()
    s.settimeout(0.7)
    try:
        return s.connect_ex(("127.0.0.1", 4002)) == 0
    finally:
        s.close()

def read_jsonl(path):
    """Read a .jsonl file into a list of dicts; [] if missing/unreadable."""
    import json as _json
    try:
        with open(path, encoding="utf-8") as f:
            return [_json.loads(line) for line in f if line.strip()]
    except Exception:
        return []


def profile_advisor():
    """Advise-only guidance for the 🛡/🚀 risk-profile toggle. Returns
    (icon, headline, [reason lines]). Growth is recommended ONLY when every
    available signal is benign; any red flag recommends Conservative; mixed
    or thin data → hold current. Signals (all produced elsewhere already):
    pipeline regime, Markov P(HIGH_VOL) at horizon, live drawdown vs the
    execution engine's tracked NAV peak, and realized NAV vol from the
    account history. Never raises — the sidebar must render with no data."""
    import json as _json
    greens, ambers, reds, rows = 0, 0, 0, []

    def _sig(status, text):
        nonlocal greens, ambers, reds
        icon = {"g": "🟢", "a": "🟡", "r": "🔴"}[status]
        if   status == "g": greens += 1
        elif status == "a": ambers += 1
        else:               reds   += 1
        rows.append(f"{icon} {text}")

    # 1) Detected regime (pipeline cache)
    try:
        _c = load_cache() if cache_ready() else None
    except Exception:
        _c = None
    if _c is not None:
        reg = str(getattr(_c.get("current_regime"), "value",
                          _c.get("current_regime")) or "unknown").lower()
        if reg in ("high_vol", "unknown"):
            _sig("r", f"Regime {reg.upper()} — hostile to risk-taking")
        else:
            _sig("g", f"Regime {reg.upper()} — no vol stress detected")
        # 2) Markov simulation: P(HIGH_VOL) at the horizon
        try:
            rp = _c["markov_result"]["simulation"]["regime_probs"]
            hv = [i for i in rp.index if "HIGH" in str(i).upper()]
            if hv:
                p = float(rp.loc[hv[0]].iloc[-1])
                s = "g" if p < 0.10 else ("a" if p < 0.25 else "r")
                _sig(s, f"P(HIGH_VOL within 63d) {p:.0%}")
        except Exception:
            pass

    # 3) Live drawdown vs the execution engine's tracked NAV peak
    hist = read_jsonl(os.path.join("reports", "account_history.jsonl"))
    navs = [(h.get("timestamp", ""), h.get("nav")) for h in hist
            if isinstance(h.get("nav"), (int, float))]
    try:
        with open(os.path.join(".nightly", "execution_state.json"),
                  encoding="utf-8") as f:
            peak = float(_json.load(f).get("nav_peak") or 0)
    except Exception:
        peak = 0.0
    if navs and peak > 0:
        dd = max(0.0, (peak - navs[-1][1]) / peak)
        s = "g" if dd < 0.03 else ("a" if dd < 0.05 else "r")
        _sig(s, f"Drawdown {dd:.1%} from NAV peak ${peak:,.0f}")

    # 4) Realized NAV vol (last snapshot per calendar day, annualized)
    if len(navs) >= 6:
        daily = {}
        for ts, nav in navs:
            daily[str(ts)[:10]] = nav
        rets = pd.Series(daily).sort_index().pct_change().dropna()
        if len(rets) >= 5:
            vol = float(rets.std() * np.sqrt(252))
            s = "g" if vol < 0.15 else ("a" if vol < 0.22 else "r")
            _sig(s, f"Realized NAV vol {vol:.0%} annualized")

    if not rows:
        return ("🟡", "No data yet — hold current profile",
                ["Run the pipeline / connect Gateway to feed the advisor"])
    if reds:
        return "🔴", "Conditions favor Conservative", rows
    if ambers or greens < 2:
        return "🟡", "Mixed signals — hold current profile", rows
    return "🟢", "Conditions favor Growth", rows


@st.cache_data(show_spinner=False)
def run_monte_carlo(_equity_series, strategy_name, cache_mtime):
    # The underscore excludes the equity series from the cache key (Streamlit
    # convention); (strategy_name, cache_mtime) fully determine it, since the
    # series comes straight out of pipeline_cache.pkl. Previously BOTH params
    # were underscored, so the key was constant and every strategy silently
    # got the first strategy's cached Monte-Carlo result.
    from monte_carlo_engine import MonteCarloEngine, MonteCarloParams
    params = MonteCarloParams(
        n_simulations=2000, method="block", block_length=15,
        horizon_days=252, run_stress=True,
        stress_vol_multiplier=2.0, stress_drawdown_shock=-0.15,
        verbose=False,
    )
    return MonteCarloEngine(params).run(_equity_series, strategy_name=strategy_name)


# ══════════════════════════════════════════════════════════
#  CHART HELPERS
# ══════════════════════════════════════════════════════════

def equity_chart(equity_df, title):
    fig = make_subplots(rows=2, cols=1, row_heights=[0.72, 0.28],
                        shared_xaxes=True, vertical_spacing=0.04)
    eq = equity_df["equity"] if "equity" in equity_df.columns else equity_df.iloc[:, 0]
    dd = equity_df["drawdown"] * 100 if "drawdown" in equity_df.columns else pd.Series(0, index=eq.index)

    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Equity",
        line=dict(color=MID_BLUE, width=2),
        fill="tozeroy", fillcolor="rgba(46,117,182,0.08)"), row=1, col=1)

    fig.add_trace(go.Scatter(x=dd.index, y=dd, name="Drawdown %",
        line=dict(color=RED, width=1.5),
        fill="tozeroy", fillcolor="rgba(198,40,40,0.12)"), row=2, col=1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#ffffff")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=0, r=0, t=40, b=0), height=380,
        xaxis2=dict(title="Date"),
        yaxis=dict(title="Equity ($)", gridcolor="#2e3542"),
        yaxis2=dict(title="Drawdown %", gridcolor="#2e3542"),
        font=dict(color="#e7e9ee"),
    )
    return fig


def metric_card(label, value, suffix="", positive_good=True):
    try:
        v   = float(value)
        cls = ""
        if positive_good:
            cls = "positive" if v > 0 else ("negative" if v < 0 else "")
        else:
            cls = "negative" if v > 0 else ("positive" if v < 0 else "")
        display = f"{v:+.2f}{suffix}" if suffix else f"{v:.3f}"
    except Exception:
        display, cls = str(value), ""
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-title">{label}</div>
      <div class="metric-value {cls}">{display}</div>
    </div>""", unsafe_allow_html=True)


def render_metrics(report):
    cols = st.columns(4)
    items = [
        ("Total Return",   report.get("total_return_pct", 0),    "%",  True),
        ("Annual Return",  report.get("annual_return_pct", 0),   "%",  True),
        ("Sharpe Ratio",   report.get("sharpe_ratio", 0),        "",   True),
        ("Max Drawdown",   report.get("max_drawdown_pct", 0),    "%",  False),
        ("Win Rate",       report.get("win_rate_pct", 0),        "%",  True),
        ("Profit Factor",  report.get("profit_factor", 0),       "×",  True),
        ("Total Trades",   report.get("total_trades", 0),        "",   True),
        ("Avg Duration",   report.get("avg_trade_duration", 0),  "d",  True),
    ]
    for i, (lbl, val, suf, pg) in enumerate(items):
        with cols[i % 4]:
            metric_card(lbl, val, suf, pg)


# ══════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="dz-header" style="font-size:20px;">'
                '<span class="dz-dot">◉</span>Quant System</div>'
                '<div class="dz-strip"></div>', unsafe_allow_html=True)
    data_dir = st.text_input("Data directory", value="data/raw")
    st.markdown("---")
    st.markdown('<div class="side-h side-blue">Display</div>',
                unsafe_allow_html=True)
    date_range = st.select_slider("Lookback window",
                                   options=["1Y","2Y","3Y","5Y","All"], value="All")
    st.markdown("---")
    st.markdown('<div class="side-h side-violet">Assets</div>',
                unsafe_allow_html=True)
    # Display-only slicer: charts and tables shrink to the selection, but the
    # pipeline, signals and trading are computed on the FULL universe always.
    try:
        _asset_opts = list(load_cache()["prices"].columns) if cache_ready() else []
    except Exception:
        _asset_opts = []
    if _asset_opts:
        asset_mode = st.radio("Show", ["All", "Top N", "Custom"], horizontal=True,
                              help="Display filter only — signals and trading always "
                                   "use the full universe.")
        if asset_mode == "Top N":
            _n = st.slider("How many", 3, len(_asset_opts),
                           min(12, len(_asset_opts)),
                           help="Universe order: indices → sectors → mega-caps → …")
            asset_sel = _asset_opts[:_n]
        elif asset_mode == "Custom":
            asset_sel = st.multiselect("Tickers", _asset_opts,
                                       default=_asset_opts[:6]) or _asset_opts
        else:
            asset_sel = _asset_opts
    else:
        asset_sel = []
    asset_filter_on = bool(_asset_opts) and len(asset_sel) < len(_asset_opts)
    if asset_filter_on:
        st.caption(f"Showing {len(asset_sel)} of {len(_asset_opts)} assets "
                   f"(display only)")
    st.markdown("---")
    st.markdown('<div class="side-h side-teal">Strategies</div>',
                unsafe_allow_html=True)
    show_mom   = st.checkbox("Momentum",        value=True)
    show_vol   = st.checkbox("Volatility",       value=True)
    show_emr   = st.checkbox("Expanded MR",      value=True)
    show_cal   = st.checkbox("Calendar Spread",  value=True)
    show_carry = st.checkbox("Carry",            value=True)
    st.markdown("---")
    st.markdown('<div class="side-h side-amber">Live</div>',
                unsafe_allow_html=True)
    _gw_up = gateway_status()
    _gw_exe = gateway_exe()
    if _gw_up:
        st.markdown("🟢 **IB Gateway: logged in**")
        st.caption("API port 4002 active — live NAV + fresh data available")
    else:
        st.markdown("🔴 **IB Gateway: not detected**")
    # Launch control is ALWAYS shown so it's easy to find: active button when
    # the Gateway is down, disabled 'running' state when it's already up.
    if _gw_exe:
        _launch = st.button(
            "✅ IB Gateway running" if _gw_up
            else f"🚀 Launch IB Gateway {gateway_version_label(_gw_exe)}",
            width="stretch", disabled=_gw_up,
            help="Opens the Gateway app — enter your PAPER credentials "
                 "+ 2FA tap, then hit ↻ Refresh.")
        if _launch and not _gw_up:
            os.startfile(_gw_exe)
            st.info("Gateway opened — log in (2FA), then ↻ Refresh now.")
    elif not _gw_up:
        st.caption("Install IB Gateway under C:\\Jts for one-click launch")
    # ── Risk profile: 🛡 conservative / 🚀 growth (advisor is advise-only;
    # switching is always Mark's click). Takes effect at the NEXT runs —
    # 18:30 pipeline (allocation cap) + 15:45 execution (caps/exits/brakes).
    import config as _cfgp
    import json as _jsonp
    _prof_now = _cfgp.active_risk_profile()
    _prof_sel = st.radio(
        "Risk profile", ["🛡 Conservative", "🚀 Growth"],
        index=1 if _prof_now == "growth" else 0,
        help="Growth trades the SAME validated signals with a growth "
             "posture: 25% per-name cap, take-profit off (winners run, "
             "trailing stop 10% after +8%), stop −10%, high-vol de-risk "
             "×0.7, drawdown brake −12%, strategy cap 55%. Expect bigger "
             "swings BOTH ways. Applies from the next scheduled runs.")
    _prof_new = "growth" if "Growth" in _prof_sel else "conservative"
    if _prof_new != _prof_now:
        try:
            os.makedirs(os.path.dirname(_cfgp.RISK_PROFILE_PATH) or ".",
                        exist_ok=True)
            with open(_cfgp.RISK_PROFILE_PATH, "w", encoding="utf-8") as f:
                _jsonp.dump({"profile": _prof_new,
                             "updated": pd.Timestamp.now()
                                          .isoformat(timespec="seconds"),
                             "source": "dashboard"}, f, indent=1)
            st.success(f"Profile → {_prof_new.upper()} — applies next run")
        except Exception as _e:
            st.error(f"Could not save profile: {_e}")
    _adv_icon, _adv_head, _adv_rows = profile_advisor()
    st.markdown(f"{_adv_icon} **Advisor: {_adv_head}**")
    with st.expander("Advisor signals"):
        for _r in _adv_rows:
            st.caption(_r)
    live_mode = st.toggle("🔴 Live refresh", value=False,
                          help="Auto re-read the pipeline cache / broker data on an interval")
    refresh_secs = st.slider("Refresh every (s)", 2, 60, 10, disabled=not live_mode)
    if st.button("↻ Refresh now", width="stretch"):
        st.rerun()
    st.markdown("---")
    st.caption("Results are cached — data only reloads on path change")


# ══════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════

st.markdown(
    '<div class="dz-header"><span class="dz-dot">◉</span>'
    'Quantitative Trading System</div>'
    '<div class="dz-strip"></div>',
    unsafe_allow_html=True,
)

# ── Load cache ────────────────────────────────────────────
if not cache_ready():
    st.error("No pipeline cache found. Run `launch.bat` or `python main.py` first.")
    st.stop()
try:
    cache = load_cache()
except Exception as e:
    st.error(f"Failed to load pipeline cache: {e}")
    st.stop()

prices_full = cache["prices"]
lookback    = {"1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "All": len(prices_full)}
prices      = prices_full.iloc[-lookback[date_range]:]
if asset_filter_on:
    _keep  = [t for t in prices.columns if t in asset_sel]
    prices = prices[_keep] if _keep else prices
tickers     = list(prices.columns)

def fsel(df, col="Ticker"):
    """Apply the sidebar asset slicer to a per-ticker summary frame.
    Display-only: no-op when the filter is off, the frame is empty, or it has
    no ticker column (strategy-level tables pass through untouched)."""
    if not asset_filter_on or df is None or getattr(df, "empty", True):
        return df
    if col in getattr(df, "columns", []):
        return df[df[col].isin(asset_sel)]
    return df

from backtest_engine import BacktestParams
bt_params = BacktestParams(
    initial_capital=100_000, capital_per_trade=0.10,
    use_vol_targeting=True, vol_target_pct=0.01,
    transaction_cost_pct=0.001, slippage_pct=0.0005,
)

# Summary row
c1, c2, c3, c4, c5 = st.columns(5)
rets_all = prices.pct_change(fill_method=None).dropna()
with c1:
    st.metric("Assets",
              f"{len(tickers)} / {len(prices_full.columns)}" if asset_filter_on
              else len(tickers),
              help="Display slicer active — pipeline uses the full universe"
              if asset_filter_on else None)
with c2:
    st.metric("History", f"{len(prices)} days")
with c3:
    avg_vol = float(rets_all.std().mean() * np.sqrt(252) * 100)
    st.metric("Avg Vol", f"{avg_vol:.1f}%")
with c4:
    avg_corr = float(np.nanmean(rets_all.corr().values[~np.eye(len(tickers), dtype=bool)]))
    st.metric("Avg Corr", f"{avg_corr:.2f}")
with c5:
    ts = cache.get("timestamp", "unknown")
    st.metric("Last Run", cache_age(), help=f"Pipeline ran at {ts}")

st.markdown("---")


# ══════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════

tab_pf, tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "💼  Portfolio",
    "📊  Equity & Metrics",
    "🌐  Regime & Markov",
    "🎲  Monte Carlo",
    "🔗  Correlation & Risk",
    "🧭  Macro & Hedging",
    "📡  Live Broker",
    "🌙  Nightly Agent",
])


# ──────────────────────────────────────────────────────────
#  TAB — PORTFOLIO HEALTH & STATUS  (live account, not backtest)
# ──────────────────────────────────────────────────────────
with tab_pf:
    st.markdown('<div class="section-header">Portfolio Health & Status</div>',
                unsafe_allow_html=True)

    _hist  = read_jsonl(os.path.join("reports", "account_history.jsonl"))
    _fills = read_jsonl(os.path.join("reports", "trades_journal.jsonl"))
    _gw_up = gateway_status()

    # ── Positions: live from the broker if connected, else last snapshot ──
    _positions, _nav, _cash, _unreal, _src = [], None, None, None, "none"
    if _gw_up:
        try:
            from data_loader import IBConfig
            import config as _cfg
            import live_broker
            _snap = live_broker.fetch_account_state(IBConfig(**_cfg.IB))
            if _snap.get("connected"):
                _nav, _cash = _snap.get("nav"), _snap.get("cash")
                _unreal = _snap.get("unrealized_pnl")
                for p in _snap.get("positions", []):
                    _positions.append({
                        "Ticker": p["Symbol"], "Shares": p["Qty"],
                        "Avg cost": p["Avg Cost"], "Price": p["Price"],
                        "Mkt value": p["Mkt Value"], "Unreal P&L": p["Unreal P&L"]})
                _src = "live"
        except Exception:
            pass
    if _src == "none" and _hist:
        # Offline fallback: reconstruct from the last snapshot + cache prices
        _last = _hist[-1]
        _nav, _cash = _last.get("nav"), _last.get("cash")
        _px = {}
        try:
            _px = {str(t): float(v) for t, v in cache["prices"].iloc[-1].items()}
        except Exception:
            pass
        for p in _last.get("positions", []):
            price = _px.get(p["ticker"], p.get("avg_cost"))
            mv = price * p["qty"]
            _positions.append({
                "Ticker": p["ticker"], "Shares": p["qty"],
                "Avg cost": round(p.get("avg_cost", 0), 2), "Price": round(price, 2),
                "Mkt value": round(mv, 2),
                "Unreal P&L": round((price - p.get("avg_cost", price)) * p["qty"], 2)})
        _unreal = round(sum(p["Unreal P&L"] for p in _positions), 2) or None
        _src = "snapshot"

    if _src == "none":
        st.info("No live account data yet. Connect IB Gateway (🟢 in the "
                "sidebar) or wait for the first execution run to snapshot the "
                "account into `reports/account_history.jsonl`.")
        st.stop()

    _badge = ("🟢 Live from IB Gateway" if _src == "live"
              else "🟡 Last saved snapshot (Gateway offline — prices from cache)")
    st.caption(_badge)

    # ── Baselines from history ────────────────────────────────────────────
    _nav0 = next((h["nav"] for h in _hist if h.get("nav")), _nav)
    _invested = sum(p["Mkt value"] for p in _positions)
    _realized = sum(float(f.get("realized_pnl") or 0) for f in _fills)
    _commish  = sum(float(f.get("commission") or 0) for f in _fills)
    _ret_dollar = (_nav - _nav0) if (_nav and _nav0) else 0.0
    _ret_pct    = (_nav / _nav0 - 1) * 100 if (_nav and _nav0) else 0.0

    def _clr(v):   # colour a number by sign
        return GREEN if v > 0 else (RED if v < 0 else GREY)

    # ── KPI row 1 — the headline ──────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Portfolio Value", f"${_nav:,.0f}" if _nav else "—")
    k2.metric("Total Return", f"${_ret_dollar:,.0f}",
              f"{_ret_pct:+.2f}% since inception")
    # Deployed % must compare like currencies: nav and cash are both BASE
    # (CAD), while _invested is the USD sum of position values — dividing
    # USD by CAD understated deployment by the FX rate (showed 72% when the
    # account was actually ~101% deployed and on USD margin, 2026-07-20).
    _deployed_pct = (((_nav - _cash) / _nav * 100)
                     if (_nav and _cash is not None) else None)
    k3.metric("Invested / Cash",
              f"${_invested:,.0f}",
              (f"{_deployed_pct:.0f}% deployed" if _deployed_pct is not None
               else "deployment n/a"),
              delta_color="off")
    k4.metric("Open Positions", len(_positions))

    # ── KPI row 2 — P&L and costs ─────────────────────────────────────────
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Unrealized P&L", f"${(_unreal or 0):,.2f}")
    k6.metric("Realized P&L", f"${_realized:,.2f}",
              help="From closed trades (sum of realized P&L in the journal).")
    k7.metric("Commissions Paid", f"${_commish:,.2f}")
    k8.metric("Cash Buffer",
              f"{(_cash / _nav * 100 if (_cash and _nav) else 0):.0f}%",
              help="Cash as a share of portfolio value — dry powder + safety.")

    # ── Return basis: invested capital vs whole account ───────────────────
    # The account is mostly cash by design, so a single "total return" hides
    # how the strategy is actually doing. These split the two apart.
    _cost_basis = _invested - (_unreal or 0)          # what you paid for holdings
    _roic = ((_unreal or 0) / _cost_basis * 100) if _cost_basis > 0 else 0.0
    try:
        import config as _cfg2
        _rf = float(_cfg2.BACKTEST.get("risk_free_rate", 0.0))
    except Exception:
        _rf = 0.0
    _cash_yr = (_cash or 0) * _rf
    st.markdown("**Return Basis** — separating strategy performance from the "
                "cash you're deliberately holding.")
    r1, r2, r3 = st.columns(3)
    r1.metric("Return on Invested Capital", f"{_roic:+.2f}%",
              f"${(_unreal or 0):,.0f} on ${_cost_basis:,.0f} deployed",
              help="P&L of your open positions relative to what you paid for "
                   "them — how the strategy is doing on the money actually at "
                   "risk, undiluted by the cash balance.")
    r2.metric("Account Return (incl. cash)", f"{_ret_pct:+.2f}%",
              f"${_ret_dollar:,.0f} on ${_nav0:,.0f}",
              help="Whole-portfolio return including the cash allocation — the "
                   "real growth of your total capital.")
    r3.metric("Est. Cash Yield", f"~${_cash_yr:,.0f}/yr",
              f"{_rf * 100:.1f}% on ${(_cash or 0):,.0f} cash",
              delta_color="off",
              help="Cash isn't idle — it earns roughly the risk-free rate at "
                   "IB (and in backtests via the T-bill sweep). Estimated from "
                   "the configured rate; actual accrual shows in NAV.")

    st.markdown("---")

    # ── Makeup: donut + positions table ───────────────────────────────────
    cA, cB = st.columns([2, 3])
    with cA:
        st.markdown("**Portfolio Makeup**")
        _labels = [p["Ticker"] for p in _positions] + (["Cash"] if _cash else [])
        _vals   = [p["Mkt value"] for p in _positions] + ([_cash] if _cash else [])
        fig_mk = go.Figure(go.Pie(
            labels=_labels, values=_vals, hole=0.55,
            marker=dict(colors=list(PALETTE) * 4 + [GREY]),
            textinfo="label+percent", sort=False))
        fig_mk.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e7e9ee"), height=300, showlegend=False,
            margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_mk, width="stretch")
    with cB:
        st.markdown("**Holdings**")
        if _positions:
            _pdf = pd.DataFrame(_positions)
            _pdf["Weight %"] = (_pdf["Mkt value"] / _nav * 100).round(1)
            _pdf["Return %"] = ((_pdf["Price"] / _pdf["Avg cost"] - 1)
                                * 100).round(2)
            _pdf = _pdf.sort_values("Mkt value", ascending=False)
            df_show(_pdf.style.format({
                "Avg cost": "${:,.2f}", "Price": "${:,.2f}",
                "Mkt value": "${:,.0f}", "Unreal P&L": "${:,.2f}",
                "Weight %": "{:.1f}%", "Return %": "{:+.2f}%"})
                .map(lambda v: f"color:{_clr(v)}",
                     subset=["Unreal P&L", "Return %"]),
                key="tbl_pf_holdings", hide_index=True)
        else:
            st.caption("No open positions — the book is all cash right now.")

    # ── Performance over time (NAV + drawdown) ────────────────────────────
    st.markdown("---")
    st.markdown("**Performance Over Time**")
    _navh = pd.DataFrame([h for h in _hist if h.get("nav")])
    if len(_navh) >= 2:
        _navh["timestamp"] = pd.to_datetime(_navh["timestamp"])
        _navh = _navh.sort_values("timestamp")
        _navh["ret_pct"] = (_navh["nav"] / _navh["nav"].iloc[0] - 1) * 100
        _navh["peak"] = _navh["nav"].cummax()
        _navh["dd_pct"] = (_navh["nav"] / _navh["peak"] - 1) * 100
        fig_pf = make_subplots(rows=2, cols=1, row_heights=[0.7, 0.3],
                               shared_xaxes=True, vertical_spacing=0.05,
                               subplot_titles=("Return % since inception",
                                               "Drawdown %"))
        fig_pf.add_trace(go.Scatter(
            x=_navh["timestamp"], y=_navh["ret_pct"], mode="lines+markers",
            line=dict(color=MID_BLUE, width=2), fill="tozeroy",
            fillcolor="rgba(78,161,255,.08)", name="Return %"), row=1, col=1)
        fig_pf.add_trace(go.Scatter(
            x=_navh["timestamp"], y=_navh["dd_pct"], mode="lines",
            line=dict(color=RED, width=1.5), fill="tozeroy",
            fillcolor="rgba(242,120,155,.10)", name="Drawdown %"), row=2, col=1)
        fig_pf.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e7e9ee"), height=340, showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0))
        fig_pf.update_yaxes(gridcolor="#2e3542")
        fig_pf.update_xaxes(gridcolor="#2e3542")
        st.plotly_chart(fig_pf, width="stretch")
        _mx = _navh["dd_pct"].min()
        st.caption(f"Tracked since {_navh['timestamp'].iloc[0].date()} · "
                   f"{len(_navh)} snapshots · max drawdown {_mx:.2f}%")
    else:
        st.caption("Performance chart needs at least two account snapshots — "
                   "one is written on every execution run, so this fills in "
                   "day by day.")

    # ── Win / Loss breakdown (from closed trades) ─────────────────────────
    st.markdown("---")
    st.markdown("**Realized Win / Loss Breakdown**")
    _closed = [f for f in _fills if float(f.get("realized_pnl") or 0) != 0]
    if _closed:
        _cl = pd.DataFrame(_closed)
        _cl["realized_pnl"] = pd.to_numeric(_cl["realized_pnl"])
        _wins = _cl[_cl["realized_pnl"] > 0]["realized_pnl"]
        _loss = _cl[_cl["realized_pnl"] < 0]["realized_pnl"]
        _wr = len(_wins) / len(_cl) * 100 if len(_cl) else 0
        _pf = (_wins.sum() / abs(_loss.sum())) if _loss.sum() != 0 else float("inf")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Win Rate", f"{_wr:.0f}%", f"{len(_wins)}W / {len(_loss)}L")
        w2.metric("Profit Factor",
                  "∞" if _pf == float("inf") else f"{_pf:.2f}",
                  help="Gross wins ÷ gross losses. >1 is profitable.")
        w3.metric("Avg Win / Loss",
                  f"${_wins.mean() if len(_wins) else 0:,.0f} / "
                  f"${_loss.mean() if len(_loss) else 0:,.0f}")
        w4.metric("Best / Worst",
                  f"${_cl['realized_pnl'].max():,.0f} / "
                  f"${_cl['realized_pnl'].min():,.0f}")
        _byt = (_cl.groupby("ticker")["realized_pnl"].sum()
                .sort_values())
        fig_wl = go.Figure(go.Bar(
            x=_byt.values, y=_byt.index, orientation="h",
            marker_color=[GREEN if v >= 0 else RED for v in _byt.values]))
        fig_wl.update_layout(
            title="Realized P&L by ticker",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e7e9ee"), height=260,
            margin=dict(l=0, r=0, t=40, b=0),
            xaxis=dict(gridcolor="#2e3542"))
        st.plotly_chart(fig_wl, width="stretch")
    else:
        st.caption("No closed trades yet — win/loss stats appear once "
                   "positions are sold (your current holdings are all still "
                   "open). Unrealized P&L above tracks them in the meantime.")

    # ── Portfolio health metrics (the extras) ─────────────────────────────
    st.markdown("---")
    st.markdown("**Portfolio Health**")
    if _positions and _invested > 0:
        # Concentration is measured WITHIN the invested book (cash excluded —
        # it's tracked separately as Cash Buffer / Gross Exposure). Otherwise
        # a mostly-cash account looks infinitely diversified.
        _w = np.array([p["Mkt value"] / _invested for p in _positions])
        _hhi = float((_w ** 2).sum())
        _eff = 1.0 / _hhi if _hhi > 0 else 0
        _top = max(_positions, key=lambda p: p["Mkt value"])
        _best = max(_positions, key=lambda p: (p["Price"] / p["Avg cost"]))
        _worst = min(_positions, key=lambda p: (p["Price"] / p["Avg cost"]))
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Largest Position",
                  f"{_top['Ticker']} {_top['Mkt value'] / _invested * 100:.0f}%",
                  help="Share of the INVESTED book in one name — concentration "
                       "risk. Cash is excluded (see Cash Buffer / Gross Exposure).")
        h2.metric("Effective # Holdings", f"{_eff:.1f}",
                  help="Diversification of the invested book: 1/Σweight². "
                       "Equals position count when equal-weighted, lower when "
                       "concentrated.")
        h3.metric("Best Holding",
                  f"{_best['Ticker']} "
                  f"{(_best['Price'] / _best['Avg cost'] - 1) * 100:+.1f}%")
        h4.metric("Worst Holding",
                  f"{_worst['Ticker']} "
                  f"{(_worst['Price'] / _worst['Avg cost'] - 1) * 100:+.1f}%")
        if len(_navh) >= 3:
            _dr = _navh["nav"].pct_change().dropna()
            _vol = _dr.std() * np.sqrt(252) * 100
            _shp = ((_dr.mean() / _dr.std()) * np.sqrt(252)
                    if _dr.std() > 0 else 0)
            h5, h6, h7, h8 = st.columns(4)
            h5.metric("NAV Volatility (ann.)", f"{_vol:.1f}%")
            h6.metric("Realized Sharpe", f"{_shp:.2f}",
                      help="Of the live NAV series — meaningful once history "
                           "builds up over weeks.")
            h7.metric("Gross Exposure",
                      f"{_invested / _nav * 100:.0f}%")
            h8.metric("Net Deployed", f"${_invested:,.0f}")
    st.caption("Health metrics update every time the app reads the account. "
               "Time-series measures (Sharpe, volatility, drawdown) sharpen "
               "as the daily snapshot history grows.")


# ──────────────────────────────────────────────────────────
#  TAB 1 — EQUITY CURVES + BACKTEST METRICS
# ──────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Equity Curves & Backtest Metrics</div>',
                unsafe_allow_html=True)

    with st.expander("📂 Price History (normalised)", expanded=False):
        fig_px = go.Figure()
        for t in tickers:
            norm = prices[t] / prices[t].iloc[0] * 100
            fig_px.add_trace(go.Scatter(x=norm.index, y=norm, name=t, mode="lines"))
        fig_px.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="#2e3542"), font=dict(color="#e7e9ee"),
            height=300, margin=dict(l=0,r=0,t=10,b=0),
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_px, width="stretch")

    labels = []
    if show_mom:   labels.append("Momentum")
    if show_vol:   labels.append("Volatility")
    if show_emr:   labels.append("Expanded MR")
    if show_cal:   labels.append("Calendar Spread")
    if show_carry: labels.append("Carry")

    if not labels:
        st.info("Enable at least one strategy in the sidebar.")
    else:
        stabs = st.tabs(labels)
        idx = 0

        if show_mom:
            with stabs[idx]:
                try:
                    mom_bt   = cache.get("mom_bt_result"); mom_bt = mom_bt if isinstance(mom_bt, dict) else {}
                    mom_sigs = cache.get("mom_signals"); mom_sigs = mom_sigs if mom_sigs is not None else pd.DataFrame()
                    mom_cs   = cache.get("mom_cs"); mom_cs = mom_cs if mom_cs is not None else pd.DataFrame()
                    mom_tk   = mom_sigs.iloc[0]["Ticker"] if mom_sigs is not None and not mom_sigs.empty else ""
                    ec = mom_bt.get("equity_curve")
                    if ec is not None and not ec.empty:
                        if "date" in ec.columns:
                            ec = ec.set_index("date")
                        st.plotly_chart(equity_chart(ec, f"Momentum — {mom_tk}"), width="stretch")
                        render_metrics(mom_bt["report"])
                    else:
                        st.warning("No trades produced on this dataset.")
                    st.markdown("#### Signal Table")
                    df_show(fsel(mom_sigs).style.format(precision=3), key="tbl_mom_signals")
                    if mom_cs is not None and not mom_cs.empty:
                        st.markdown("#### Cross-Sectional Ranking")
                        fig_cs = px.bar(
                            fsel(mom_cs, "ticker").sort_values("momentum_score", ascending=True),
                            x="momentum_score", y="ticker", orientation="h",
                            color="momentum_score",
                            color_continuous_scale=["#f2789b","#98a2b3","#5fd38d"],
                            title="Momentum Scores",
                        )
                        fig_cs.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e7e9ee"), height=280,
                            margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False,
                        )
                        st.plotly_chart(fig_cs, width="stretch")
                except Exception as e:
                    st.error(f"Momentum: {e}")
            idx += 1

        if show_vol:
            with stabs[idx]:
                try:
                    vol_bt   = cache.get("vol_bt_result"); vol_bt = vol_bt if isinstance(vol_bt, dict) else {}
                    vol_sigs = cache.get("vol_signals"); vol_sigs = vol_sigs if vol_sigs is not None else pd.DataFrame()
                    vol_surf = cache.get("vol_surface"); vol_surf = vol_surf if vol_surf is not None else pd.DataFrame()
                    vol_tk   = vol_sigs.iloc[0]["Ticker"] if vol_sigs is not None and not vol_sigs.empty else ""
                    ec = vol_bt.get("equity_curve")
                    if ec is not None and not ec.empty:
                        if "date" in ec.columns:
                            ec = ec.set_index("date")
                        st.plotly_chart(equity_chart(ec, f"Volatility — {vol_tk}"), width="stretch")
                        render_metrics(vol_bt["report"])
                    else:
                        st.warning("No trades produced on this dataset.")
                    if vol_surf is not None and not vol_surf.empty:
                        st.markdown("#### Volatility Surface")
                        df_show(fsel(vol_surf).style.format(precision=3), key="tbl_vol_surface")
                    if not vol_sigs.empty and "RV_Med_%" in vol_sigs.columns:
                        fig_vb = px.bar(fsel(vol_sigs), x="Ticker", y="RV_Med_%",
                                        color="Vol_Regime", title="Realised Vol (21d) by Asset",
                                        color_discrete_map={
                                            "high_expanding": RED, "high_compressing": AMBER,
                                            "low_expanding":  MID_BLUE, "low_compressing": GREEN,
                                        })
                        fig_vb.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e7e9ee"), height=300,
                            margin=dict(l=0,r=0,t=40,b=0),
                        )
                        st.plotly_chart(fig_vb, width="stretch")
                except Exception as e:
                    st.error(f"Volatility: {e}")
            idx += 1

        if show_emr:
            with stabs[idx]:
                try:
                    emr_bt   = cache.get("expanded_bt"); emr_bt = emr_bt if isinstance(emr_bt, dict) else {}
                    emr_sigs = cache.get("expanded_summary"); emr_sigs = emr_sigs if emr_sigs is not None else pd.DataFrame()
                    emr_tk   = emr_sigs.iloc[0]["Ticker"] if emr_sigs is not None and not emr_sigs.empty else ""
                    ec = emr_bt.get("equity_curve")
                    if ec is not None and not ec.empty:
                        if "date" in ec.columns:
                            ec = ec.set_index("date")
                        st.plotly_chart(equity_chart(ec, f"Expanded MR — {emr_tk}"), width="stretch")
                        render_metrics(emr_bt["report"])
                    else:
                        st.warning("No trades produced on this dataset.")
                    if emr_sigs is not None and not emr_sigs.empty:
                        st.markdown("#### Signal Table")
                        df_show(fsel(emr_sigs).style.format(precision=3), key="tbl_emr_signals")
                except Exception as e:
                    st.error(f"Expanded MR: {e}")

        if show_cal:
            with stabs[idx]:
                try:
                    cal_bt   = cache.get("cal_bt_result"); cal_bt = cal_bt if isinstance(cal_bt, dict) else {}
                    cal_sigs = cache.get("cal_summary"); cal_sigs = cal_sigs if cal_sigs is not None else pd.DataFrame()
                    cal_tk   = cal_sigs.iloc[0]["Ticker"] if cal_sigs is not None and not cal_sigs.empty else ""
                    ec = cal_bt.get("equity_curve")
                    if ec is not None and not ec.empty:
                        if "date" in ec.columns:
                            ec = ec.set_index("date")
                        st.plotly_chart(equity_chart(ec, f"Calendar Spread — {cal_tk}"), width="stretch")
                        render_metrics(cal_bt["report"])
                    else:
                        st.warning("No trades produced — tickers may not pass OU filters on this dataset.")
                    if cal_sigs is not None and not cal_sigs.empty:
                        st.markdown("#### Spread Quality Table")
                        df_show(fsel(cal_sigs).style.format({"Half_Life":"{:.1f}","Hurst":"{:.3f}","Latest_Z":"{:.2f}"}, na_rep="—"), key="tbl_cal_signals")
                        # Z-score bar chart
                        z_data = fsel(cal_sigs).dropna(subset=["Latest_Z"])
                        if not z_data.empty:
                            fig_z = px.bar(z_data.sort_values("Latest_Z"), x="Ticker", y="Latest_Z",
                                           color="Latest_Z",
                                           color_continuous_scale=[[0,"#f2789b"],[0.5,"#444"],[1,"#4ea1ff"]],
                                           title="Calendar Spread Current Z-Score")
                            fig_z.add_hline(y=2.0,  line_dash="dash", line_color="#4ea1ff", annotation_text="Entry +2σ")
                            fig_z.add_hline(y=-2.0, line_dash="dash", line_color="#f2789b", annotation_text="Entry -2σ")
                            fig_z.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                                font=dict(color="#e7e9ee"), height=300,
                                                margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False)
                            st.plotly_chart(fig_z, width="stretch")
                except Exception as e:
                    st.error(f"Calendar Spread: {e}")
            idx += 1

        if show_carry:
            with stabs[idx]:
                try:
                    carry_bt   = cache.get("carry_bt_result"); carry_bt = carry_bt if isinstance(carry_bt, dict) else {}
                    carry_sigs = cache.get("carry_summary"); carry_sigs = carry_sigs if carry_sigs is not None else pd.DataFrame()
                    ec = carry_bt.get("equity_curve")
                    if ec is not None and not ec.empty:
                        if "date" in ec.columns:
                            ec = ec.set_index("date")
                        st.plotly_chart(equity_chart(ec, "Carry Strategy"), width="stretch")
                        render_metrics(carry_bt["report"])
                    else:
                        st.warning("No trades produced — carry spread may be below minimum threshold.")

                    if carry_sigs is not None and not carry_sigs.empty:
                        st.markdown("#### Carry Rankings")
                        c1, c2 = st.columns(2)
                        with c1:
                            df_show(fsel(carry_sigs).style.format({"Carry_Prior_%":"{:.2f}","Carry_Est_%":"{:.2f}"}, na_rep="—"),
                                    key="tbl_carry_rankings")
                        with c2:
                            fig_c = px.bar(fsel(carry_sigs).sort_values("Carry_Est_%"),
                                           x="Ticker", y="Carry_Est_%",
                                           color="Signal",
                                           color_discrete_map={1: "#4ea1ff", -1: "#f2789b", 0: "#98a2b3"},
                                           title="Estimated Carry % (annualised)")
                            fig_c.add_hline(y=0, line_color="#888", line_width=1)
                            fig_c.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                                font=dict(color="#e7e9ee"), height=300,
                                                margin=dict(l=0,r=0,t=40,b=0))
                            st.plotly_chart(fig_c, width="stretch")
                except Exception as e:
                    st.error(f"Carry: {e}")


# ──────────────────────────────────────────────────────────
#  TAB 2 — REGIME DETECTION + MARKOV
# ──────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Regime Detection & Markov Chain Probabilities</div>',
                unsafe_allow_html=True)

    try:
        regime_info    = cache.get("regime_info", {})
        current_regime = cache.get("current_regime")
        regime_str     = current_regime.value if hasattr(current_regime, "value") else str(current_regime or "unknown")
    except Exception as e:
        st.error(f"Regime error: {e}")
        st.stop()

    colour = REGIME_COLOURS.get(regime_str, GREY)
    st.markdown(f"""
    <div style="background:{colour}22; border:2px solid {colour};
                border-radius:10px; padding:20px 28px; margin-bottom:24px;">
      <div style="color:#aaa; font-size:12px; font-weight:600; letter-spacing:1px;">CURRENT REGIME</div>
      <div style="color:{colour}; font-size:36px; font-weight:800; margin-top:6px;">
        {regime_str.upper().replace("_"," ")}
      </div>
    </div>""", unsafe_allow_html=True)

    metrics = regime_info.get("metrics", {})
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Annualised Vol", float(metrics.get("ann_vol", 0))*100, "%", False)
    with c2: metric_card("ADX Proxy",      float(metrics.get("adx_proxy", 0)),    "",  True)
    with c3: metric_card("Hurst Exponent", float(metrics.get("hurst", 0.5)),      "",  False)

    st.markdown("---")

    markov = cache.get("markov_result")

    if markov:
        cl, cr = st.columns(2)

        with cl:
            st.markdown("#### Transition Matrix")
            tm = markov["transition_matrix"].round(3)
            fig_tm = px.imshow(tm,
                color_continuous_scale=[[0,"#0E1117"],[0.5,MID_BLUE],[1,"#90CAF9"]],
                text_auto=".2f", title="P(row → col)", aspect="auto")
            fig_tm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=320,
                margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False,
            )
            st.plotly_chart(fig_tm, width="stretch")

        with cr:
            st.markdown("#### Steady-State Distribution")
            ss = markov["steady_state"].sort_values(ascending=False)
            fig_ss = px.bar(x=ss.values, y=ss.index, orientation="h",
                            color=ss.values,
                            color_continuous_scale=[[0,GREY],[1,MID_BLUE]],
                            title="Long-run regime probabilities")
            fig_ss.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=320,
                margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False,
                xaxis=dict(title="Probability", gridcolor="#2e3542"), showlegend=False,
            )
            st.plotly_chart(fig_ss, width="stretch")

        st.markdown("#### Forward Regime Probability Fan")
        regime_probs = markov["simulation"]["regime_probs"]
        fig_fan = go.Figure()
        for r in regime_probs.index:
            if regime_probs.loc[r].max() < 0.01:
                continue
            col_r = REGIME_COLOURS.get(r, GREY)
            fig_fan.add_trace(go.Scatter(
                x=list(regime_probs.columns), y=regime_probs.loc[r].values,
                name=r, line=dict(color=col_r, width=2),
            ))
        fig_fan.update_layout(
            title=f"Regime Probability — Next {markov['simulation']['horizon_days']} Days",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Days forward", gridcolor="#2e3542"),
            yaxis=dict(title="Probability", gridcolor="#2e3542", range=[0,1]),
            font=dict(color="#e7e9ee"), height=350,
            margin=dict(l=0,r=0,t=40,b=0), legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_fan, width="stretch")

        st.markdown("#### Regime Checkpoints")
        ck_rows = []
        for day_key, ck in markov["checkpoints"].items():
            ck_rows.append({
                "Horizon":     day_key,
                "Most Likely": ck["most_likely"],
                "Probability": f"{ck['probability']:.1%}",
                **{r: f"{v:.1%}" for r, v in ck["distribution"].items()},
            })
        df_show(pd.DataFrame(ck_rows), key="tbl_markov_checkpoints")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Transition Risk (63d)",
                      f"{markov['transition_risk']*100:.1f}%",
                      help="P(at least one regime change in 63 days)")
        with c2:
            soj  = markov["sojourn_times"]
            best = soj.idxmax()
            st.metric("Longest Expected Stay", f"{best}: {soj[best]:.0f}d avg")


# ──────────────────────────────────────────────────────────
#  TAB 3 — MONTE CARLO FAN CHARTS
# ──────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Monte Carlo Stress Testing</div>',
                unsafe_allow_html=True)

    mc_strat = st.selectbox("Strategy to stress-test",
                             ["Momentum","Volatility","Expanded MR","Calendar Spread","Carry"])

    with st.spinner(f"Running 2,000 simulations on {mc_strat}..."):
        try:
            if mc_strat == "Momentum":
                bt_res = cache.get("mom_bt_result"); bt_res = bt_res if isinstance(bt_res, dict) else {}
            elif mc_strat == "Volatility":
                bt_res = cache.get("vol_bt_result"); bt_res = bt_res if isinstance(bt_res, dict) else {}
            elif mc_strat == "Calendar Spread":
                bt_res = cache.get("cal_bt_result"); bt_res = bt_res if isinstance(bt_res, dict) else {}
            elif mc_strat == "Carry":
                bt_res = cache.get("carry_bt_result"); bt_res = bt_res if isinstance(bt_res, dict) else {}
            else:
                bt_res = cache.get("expanded_bt"); bt_res = bt_res if isinstance(bt_res, dict) else {}

            ec_df = bt_res.get("equity_curve") if bt_res else None
            if ec_df is None or ec_df.empty:
                st.warning("No equity curve available — no trades on this dataset.")
                st.stop()

            ec_series = (ec_df.set_index("date")["equity"]
                         if "date" in ec_df.columns else ec_df["equity"])
            mc_result = run_monte_carlo(ec_series, mc_strat,
                                        os.path.getmtime(CACHE_FILE))
        except Exception as e:
            st.error(f"Monte Carlo error: {e}")
            st.stop()

    if mc_result:
        fan    = mc_result["base"]["fan_chart"]
        horizon = mc_result["base"]["horizon_days"]
        days    = list(range(1, horizon + 1))

        # Fan chart
        fig_mc = go.Figure()
        for upper_k, lower_k, fill_c in [
            ("p95","p05","rgba(46,117,182,0.10)"),
            ("p75","p25","rgba(46,117,182,0.18)"),
        ]:
            if upper_k in fan and lower_k in fan:
                fig_mc.add_trace(go.Scatter(
                    x=days+days[::-1],
                    y=list(fan[upper_k])+list(fan[lower_k])[::-1],
                    fill="toself", fillcolor=fill_c,
                    line=dict(color="rgba(0,0,0,0)"),
                    showlegend=True, name=f"{upper_k}–{lower_k}",
                ))
        if "p50" in fan:
            fig_mc.add_trace(go.Scatter(
                x=days, y=fan["p50"], name="Median",
                line=dict(color=MID_BLUE, width=2.5),
            ))
        fig_mc.add_hline(y=1.0, line_dash="dash", line_color=GREY,
                         annotation_text="Breakeven")
        fig_mc.update_layout(
            title=f"{mc_strat} — Simulated Equity Paths ({horizon}d, normalised)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Days forward", gridcolor="#2e3542"),
            yaxis=dict(title="Equity (base=1.0)", gridcolor="#2e3542"),
            font=dict(color="#e7e9ee"), height=420,
            margin=dict(l=0,r=0,t=50,b=0), legend=dict(orientation="h"),
        )
        st.plotly_chart(fig_mc, width="stretch")

        # Base vs stress comparison
        if mc_result.get("stress"):
            st.markdown("#### Base vs Stress Scenario")
            base_s   = mc_result["base"]["summary"]
            stress_s = mc_result["stress"]["summary"]
            rows = []
            for m in ["Sharpe_Ratio","Final_Return_%","Max_Drawdown_%","Sortino_Ratio"]:
                rows.append({
                    "Metric":          m.replace("_"," "),
                    "Base p05":        base_s[m].get("p05",0),
                    "Base Median":     base_s[m].get("p50",0),
                    "Base p95":        base_s[m].get("p95",0),
                    "Stress p05":      stress_s[m].get("p05",0),
                    "Stress Median":   stress_s[m].get("p50",0),
                    "Stress p95":      stress_s[m].get("p95",0),
                })
            df_show(pd.DataFrame(rows).set_index("Metric").style.format("{:.3f}"),
                    key="tbl_mc_metrics")

            # Sharpe distribution overlay
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=mc_result["base"]["sharpes"],
                name="Base", nbinsx=60, marker_color=MID_BLUE, opacity=0.7))
            fig_dist.add_trace(go.Histogram(x=mc_result["stress"]["sharpes"],
                name="Stress", nbinsx=60, marker_color=RED, opacity=0.7))
            fig_dist.add_vline(x=mc_result["observed_sharpe"],
                line_dash="dash", line_color=GREEN,
                annotation_text=f"Observed={mc_result['observed_sharpe']:.2f}",
                annotation_font_color=GREEN)
            fig_dist.update_layout(
                barmode="overlay",
                title="Sharpe Distribution — Base vs Stress",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Sharpe Ratio", gridcolor="#2e3542"),
                yaxis=dict(title="Count", gridcolor="#2e3542"),
                font=dict(color="#e7e9ee"), height=320,
                margin=dict(l=0,r=0,t=50,b=0), legend=dict(orientation="h"),
            )
            st.plotly_chart(fig_dist, width="stretch")

        # Significance test
        sig = mc_result.get("sharpe_test", {})
        if sig:
            st.markdown("#### Sharpe Significance Test")
            sig_colour = GREEN if sig.get("significant") else RED
            st.markdown(f"""
            <div style="background:{sig_colour}22; border:1px solid {sig_colour};
                        border-radius:8px; padding:14px 20px;">
              <b style="color:{sig_colour};">
                {'✅ SIGNIFICANT' if sig.get('significant') else '❌ NOT SIGNIFICANT'}
              </b><br>
              <span style="color:#ccc;">{sig.get('interpretation','')}</span>
            </div>""", unsafe_allow_html=True)

            null_dist = sig.get("null_distribution")
            if null_dist is not None and len(null_dist) > 0:
                fig_sig = go.Figure()
                fig_sig.add_trace(go.Histogram(x=null_dist, name="Null (reshuffled)",
                    nbinsx=60, marker_color=GREY, opacity=0.75))
                fig_sig.add_vline(x=sig.get("observed_sharpe",0),
                    line_dash="dash", line_color=GREEN, line_width=2,
                    annotation_text=f"Observed={sig.get('observed_sharpe',0):.3f}",
                    annotation_font_color=GREEN)
                fig_sig.update_layout(
                    title=f"Bootstrap Null Distribution (p={sig.get('p_value',1):.3f})",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title="Sharpe Ratio", gridcolor="#2e3542"),
                    yaxis=dict(title="Count", gridcolor="#2e3542"),
                    font=dict(color="#e7e9ee"), height=300,
                    margin=dict(l=0,r=0,t=50,b=0),
                )
                st.plotly_chart(fig_sig, width="stretch")


# ──────────────────────────────────────────────────────────
#  TAB 4 — CORRELATION HEATMAPS + RISK MONITOR
# ──────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Correlation Heatmaps & Risk Monitor</div>',
                unsafe_allow_html=True)

    rets = prices.pct_change(fill_method=None).dropna()

    cl, cr = st.columns(2)

    with cl:
        st.markdown("#### Asset Return Correlation")
        corr = rets.corr()
        fig_corr = px.imshow(corr,
            color_continuous_scale=[[0,"#f2789b"],[0.5,"#0E1117"],[1,"#2a5b96"]],
            zmin=-1, zmax=1, text_auto=".2f",
            title="Full-period pairwise correlation", aspect="auto")
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e7e9ee"), height=380,
            margin=dict(l=0,r=0,t=40,b=0),
        )
        st.plotly_chart(fig_corr, width="stretch")

    with cr:
        st.markdown("#### Rolling 60d Correlation")
        pair_options = [f"{a} / {b}" for i,a in enumerate(tickers) for b in tickers[i+1:]]
        if pair_options:
            sel_pair = st.selectbox("Asset pair", pair_options)
            a_tk, b_tk = sel_pair.split(" / ")
            roll_corr = rets[a_tk].rolling(60).corr(rets[b_tk]).dropna()
            fig_rc = go.Figure()
            fig_rc.add_trace(go.Scatter(x=roll_corr.index, y=roll_corr,
                name="60d corr", line=dict(color=MID_BLUE, width=1.8),
                fill="tozeroy", fillcolor="rgba(46,117,182,0.10)"))
            fig_rc.add_hline(y=0.7, line_dash="dash", line_color=AMBER,
                             annotation_text="High corr threshold")
            fig_rc.add_hline(y=0, line_color=GREY, line_width=0.8)
            fig_rc.update_layout(
                title=f"Rolling Correlation: {a_tk} vs {b_tk}",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#2e3542"),
                yaxis=dict(title="Correlation", gridcolor="#2e3542", range=[-1,1]),
                font=dict(color="#e7e9ee"), height=380,
                margin=dict(l=0,r=0,t=40,b=0),
            )
            st.plotly_chart(fig_rc, width="stretch")

    # Universe screener scores
    st.markdown("---")
    st.markdown("#### Universe Screener Scores")
    try:
        screen = cache.get("screen_result") or {}
        single = screen.get("single_asset_ranking")
    except Exception as e:
        st.error(f"Screener error: {e}")
        single = None

    if single is not None and not single.empty:
        single = fsel(single)
        ca, cb = st.columns(2)
        with ca:
            fig_mr = px.bar(single.sort_values("MR_Score"),
                x="MR_Score", y="Ticker", orientation="h",
                color="MR_Score",
                color_continuous_scale=[[0,GREY],[1,MID_BLUE]],
                title="Mean Reversion Score (0–1)", text="Recommended")
            fig_mr.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=300,
                margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False,
            )
            st.plotly_chart(fig_mr, width="stretch")

        with cb:
            fig_hurst = px.bar(single.sort_values("Hurst"),
                x="Hurst", y="Ticker", orientation="h",
                color="Hurst",
                color_continuous_scale=[[0,MID_BLUE],[0.5,AMBER],[1,RED]],
                title="Hurst Exponent (< 0.45 = mean-reverting)")
            fig_hurst.add_vline(x=0.45, line_dash="dash", line_color=GREEN,
                                annotation_text="MR threshold (0.45)")
            fig_hurst.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=300,
                margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False,
            )
            st.plotly_chart(fig_hurst, width="stretch")

    # Volatility risk panel
    st.markdown("---")
    st.markdown("#### Volatility Risk Panel")
    rv_data = {f"{w}d": rets.rolling(w).std().iloc[-1]*np.sqrt(252)*100
               for w in [10, 21, 63]}
    rv_df = pd.DataFrame(rv_data, index=tickers)

    fig_rv = go.Figure()
    for i, (col_name, col_colour) in enumerate(zip(rv_df.columns, [MID_BLUE, AMBER, RED])):
        fig_rv.add_trace(go.Bar(name=f"RV {col_name}", x=rv_df.index,
                                y=rv_df[col_name], marker_color=col_colour))
    fig_rv.update_layout(
        barmode="group", title="Realised Volatility — 10d / 21d / 63d (annualised %)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#2e3542"), yaxis=dict(title="Vol %", gridcolor="#2e3542"),
        font=dict(color="#e7e9ee"), height=300,
        margin=dict(l=0,r=0,t=50,b=0), legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_rv, width="stretch")

    # Correlation monitor risk score
    st.markdown("---")
    st.markdown("#### Portfolio Risk Monitor")
    with st.spinner("Running correlation monitor..."):
        try:
            # MonitorParams is named CorrelationMonitorParams in this codebase
            mon_res = cache.get("orch_result", {}) or {}
            monitor = mon_res.get("monitor_result") if isinstance(mon_res, dict) else None
            # risk_score / high_corr_pairs / concentration / corr_matrix live
            # INSIDE monitor_result, not on orch_result — reading them off
            # mon_res always returned the defaults (risk score stuck at 0).
            monitor = monitor if isinstance(monitor, dict) else {}
            risk_score  = monitor.get("risk_score", 0)
            score_colour = GREEN if risk_score < 30 else (AMBER if risk_score < 60 else RED)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""<div class="metric-card" style="border-left-color:{score_colour}">
                  <div class="metric-title">RISK SCORE</div>
                  <div class="metric-value" style="color:{score_colour};">{risk_score} / 100</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                hcp = monitor.get("high_corr_pairs", [])
                st.markdown(f"""<div class="metric-card">
                  <div class="metric-title">HIGH CORR PAIRS</div>
                  <div class="metric-value">{len(hcp)}</div>
                </div>""", unsafe_allow_html=True)
            with c3:
                warns = monitor.get("concentration", {}).get("warnings", [])
                st.markdown(f"""<div class="metric-card">
                  <div class="metric-title">CONCENTRATION WARNINGS</div>
                  <div class="metric-value">{len(warns)}</div>
                </div>""", unsafe_allow_html=True)

            corr_mat = monitor.get("corr_matrix")
            if corr_mat is not None and not corr_mat.empty and corr_mat.shape[0] > 1:
                fig_mon = px.imshow(corr_mat,
                    color_continuous_scale=[[0,"#0E1117"],[0.5,AMBER],[1,RED]],
                    zmin=-1, zmax=1, text_auto=".2f",
                    title="Strategy Return Correlation Matrix", aspect="auto")
                fig_mon.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e7e9ee"), height=280,
                    margin=dict(l=0,r=0,t=40,b=0),
                )
                st.plotly_chart(fig_mon, width="stretch")

            if warns:
                st.warning("**Concentration Warnings:**\n" + "\n".join(f"- {w}" for w in warns))
            if hcp:
                st.warning("**High Corr Pairs:**\n" +
                           "\n".join(f"- {a} ↔ {b}: {c:.3f}" for a,b,c in hcp))
            if not warns and not hcp:
                st.success("✅ Portfolio well diversified — no issues detected.")
        except Exception as e:
            st.info(f"Monitor: {e}")

    # Cluster map
    if 'screen' in dir():
        clusters = screen.get("clusters", {})
        if clusters:
            st.markdown("---")
            st.markdown("#### Correlation Clusters")
            for cid, stats in clusters.items():
                col_c = GREEN if stats["avg_corr"] < 0.7 else (AMBER if stats["avg_corr"] < 0.85 else RED)
                st.markdown(f"""
                <div style="background:#1f242e; border-left:4px solid {col_c};
                            border-radius:6px; padding:12px 18px; margin-bottom:8px;">
                  <b>Cluster {cid}</b> — {', '.join(stats['members'])}
                  <span style="color:{col_c}; margin-left:16px;">avg corr: {stats['avg_corr']:.2f}</span>
                </div>""", unsafe_allow_html=True)



# ──────────────────────────────────────────────────────────
#  TAB 5 — MACRO OVERLAY + TAIL RISK HEDGE
# ──────────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Macro Overlay & Tail Risk Hedging</div>',
                unsafe_allow_html=True)

    macro_result = cache.get("macro_result"); macro_result = macro_result if isinstance(macro_result, dict) else {}
    tail_result  = cache.get("tail_result"); tail_result = tail_result if isinstance(tail_result, dict) else {}

    # ── Macro shift probability badge ─────────────────────
    shift_prob = macro_result.get("regime_shift_probability", 0.0)
    next_regime= macro_result.get("likely_next_regime", "—")
    confidence = macro_result.get("confidence", 0.0)
    should_reduce = macro_result.get("should_reduce_risk", False)

    badge_col = RED if should_reduce else (AMBER if shift_prob > 0.30 else GREEN)
    st.markdown(f"""
    <div style="background:{badge_col}22; border:2px solid {badge_col};
                border-radius:10px; padding:20px 28px; margin-bottom:24px;">
      <div style="color:#aaa; font-size:12px; font-weight:600; letter-spacing:1px;">
        MACRO REGIME SHIFT SIGNAL
      </div>
      <div style="display:flex; align-items:baseline; gap:32px; margin-top:8px;">
        <div>
          <div style="color:{badge_col}; font-size:42px; font-weight:800;">
            {shift_prob:.0%}
          </div>
          <div style="color:#aaa; font-size:12px;">shift probability</div>
        </div>
        <div>
          <div style="color:#ffffff; font-size:24px; font-weight:600;">
            {next_regime.upper().replace("_"," ")}
          </div>
          <div style="color:#aaa; font-size:12px;">likely next regime ({confidence:.0%} confidence)</div>
        </div>
        <div>
          <div style="color:{'#f2789b' if should_reduce else '#5fd38d'}; font-size:20px; font-weight:600;">
            {"⚠ REDUCE RISK" if should_reduce else "✓ NORMAL RISK"}
          </div>
          <div style="color:#aaa; font-size:12px;">allocation guidance</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    # ── Signal breakdown ──────────────────────────────────
    st.markdown("#### Signal Components")
    raw_signals = macro_result.get("signal_scores") or macro_result.get("raw_signals") or {}
    if raw_signals:
        col_a, col_b = st.columns([2, 3])
        with col_a:
            signal_labels = {
                "risk_off":              "Risk-Off (Eq↓ Bonds↑)",
                "flight_to_safety":      "Flight to Safety (Gold+Bond↑)",
                "inflation":             "Inflation Signal (Gold↑ Bond↓)",
                "correlation_breakdown": "Correlation Breakdown",
                "trend_alignment":       "Trend Alignment",
            }
            rows = [{"Signal": signal_labels.get(k, k),
                     "Score":  v,
                     "Bar":    "█" * int(v * 20)}
                    for k, v in raw_signals.items()]
            df_sig = pd.DataFrame(rows)
            df_show(df_sig.style.background_gradient(subset=["Score"],
                    cmap="RdYlGn_r").format({"Score": "{:.3f}"}),
                    key="tbl_macro_signals", hide_index=True)

        with col_b:
            # Signal scores radial / bar chart
            try:
                fig_sig = go.Figure(go.Bar(
                    x=list(raw_signals.values()),
                    y=[signal_labels.get(k,k) for k in raw_signals.keys()],
                    orientation="h",
                    marker=dict(
                        color=list(raw_signals.values()),
                        colorscale=[[0,"#4ea1ff"],[0.5,"#f2b84b"],[1,"#f2789b"]],
                        cmin=0, cmax=1,
                    ),
                ))
                fig_sig.add_vline(x=0.5, line_dash="dash", line_color="#888",
                                  annotation_text="Alert threshold")
                fig_sig.update_layout(
                    title="Macro Signal Scores (0 = off, 1 = max)",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e7e9ee"), height=300,
                    xaxis=dict(range=[0,1], gridcolor="#333"),
                    yaxis=dict(gridcolor="#333"),
                    margin=dict(l=0,r=0,t=40,b=0),
                )
                st.plotly_chart(fig_sig, width="stretch")
            except Exception as e:
                st.warning(f"Signal chart: {e}")
    else:
        st.info("Macro overlay data not in cache — run the pipeline to populate.")

    # ── Macro signal history ──────────────────────────────
    st.markdown("---")
    st.markdown("#### Macro Signal History (trailing 252 days)")
    try:
        sys.path.insert(0, ".")
        from macro_overlay import MacroOverlay, MacroOverlayParams
        m_params = MacroOverlayParams(
            equity_tickers=[t for t in ["QQQ","SP500","AAPL","XLF"] if t in prices.columns],
            bond_tickers  =[t for t in ["TLT"]                       if t in prices.columns],
            gold_tickers  =[t for t in ["GLD"]                       if t in prices.columns],
        )
        macro_inst = MacroOverlay(prices, m_params)
        hist_df    = macro_inst.signal_history(252)

        if not hist_df.empty:
            fig_hist = go.Figure()
            sig_cols  = {
                "risk_off":              (RED,      "Risk-Off"),
                "flight_to_safety":      ("#B71C1C","Flight to Safety"),
                "inflation":             (AMBER,    "Inflation"),
                "correlation_breakdown": ("#98a2b3","Corr Breakdown"),
                "trend_alignment":       (GREEN,    "Trend Alignment"),
            }
            for col, (clr, lbl) in sig_cols.items():
                if col in hist_df.columns:
                    fig_hist.add_trace(go.Scatter(
                        x=hist_df.index, y=hist_df[col],
                        name=lbl, line=dict(color=clr, width=1.5),
                        fill="tozeroy", fillcolor=f"rgba({int(clr[1:3],16)},{int(clr[3:5],16)},{int(clr[5:7],16)},0.10)" if (isinstance(clr,str) and clr.startswith("#") and len(clr)==7) else None,
                    ))
            fig_hist.add_hline(y=0.5, line_dash="dash", line_color="#555",
                               annotation_text="Alert threshold (0.5)")
            fig_hist.update_layout(
                title="Rolling Macro Signal Scores",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=350,
                xaxis=dict(gridcolor="#222"),
                yaxis=dict(range=[0,1], gridcolor="#222", title="Signal Score"),
                legend=dict(orientation="h", y=-0.2),
                margin=dict(l=0,r=0,t=40,b=0),
            )
            st.plotly_chart(fig_hist, width="stretch")
            st.caption("Scores range 0–1. Spikes above 0.5 (dashed line) are actionable alerts. "
                       "Flight-to-safety + Risk-off firing simultaneously is the strongest HIGH_VOL precursor.")
    except Exception as e:
        st.warning(f"Signal history unavailable: {e}")

    # ── Allocation tilts ──────────────────────────────────
    tilt_result = macro_result.get("tilts") or {}
    if tilt_result:
        st.markdown("---")
        st.markdown("#### Macro Allocation Tilts")
        st.caption("Multipliers applied to base allocations. Values > 1 = overweight, < 1 = underweight.")
        tilt_df = pd.DataFrame([
            {"Strategy": k.replace("_"," ").title(),
             "Tilt": v,
             "Direction": "▲ Overweight" if v > 1.05 else ("▼ Underweight" if v < 0.95 else "◆ Neutral")}
            for k, v in tilt_result.items()
        ])
        def colour_tilt(val):
            if val > 1.05: return "color: #5fd38d"
            if val < 0.95: return "color: #f2789b"
            return "color: #ffffff"
        df_show(tilt_df.style.applymap(colour_tilt, subset=["Tilt"])
                .format({"Tilt": "{:.2f}x"}),
                key="tbl_macro_tilts", hide_index=True)

    # ── Tail risk hedge panel ──────────────────────────────
    st.markdown("---")
    st.markdown("#### Tail Risk & Beta Hedge")

    tail_rep = tail_result.get("report", {}) if tail_result else {}
    if tail_rep:
        t1, t2, t3, t4, t5_col = st.columns(5)
        with t1:
            beta = tail_rep.get("current_beta", 0)
            metric_card("Portfolio Beta", beta, "", abs(beta) > 0.1)
        with t2:
            hs = tail_rep.get("current_hedge_size", 0)
            metric_card("Current Hedge", hs * 100, "%", hs < -0.02)
        with t3:
            metric_card("% Time Hedged", tail_rep.get("pct_time_hedged", 0) * 100, "%", False)
        with t4:
            metric_card("Avg Hedge Size", abs(tail_rep.get("avg_hedge_size", 0)) * 100, "%", False)
        with t5_col:
            metric_card("Max Hedge", abs(tail_rep.get("max_hedge", 0)) * 100, "%", False)

        # Beta time series
        beta_series = tail_result.get("beta_series")
        vol_series  = tail_result.get("vol_series")
        if beta_series is not None and not beta_series.empty:
            fig_beta = make_subplots(rows=2, cols=1, row_heights=[0.55, 0.45],
                                     shared_xaxes=True, vertical_spacing=0.05)
            fig_beta.add_trace(go.Scatter(
                x=beta_series.index, y=beta_series.values,
                name="Portfolio Beta", line=dict(color=MID_BLUE, width=2)
            ), row=1, col=1)
            fig_beta.add_hline(y=0, line_dash="dash", line_color="#555", row=1, col=1)
            fig_beta.add_hline(y=0.10,  line_dash="dot", line_color=AMBER,
                               annotation_text="Hedge triggers at ±0.10", row=1, col=1)
            fig_beta.add_hline(y=-0.10, line_dash="dot", line_color=AMBER, row=1, col=1)

            if vol_series is not None and not vol_series.empty:
                fig_beta.add_trace(go.Scatter(
                    x=vol_series.index, y=vol_series.values * 100,
                    name="Portfolio Vol %", line=dict(color=RED, width=1.5),
                    fill="tozeroy", fillcolor="rgba(198,40,40,0.10)"
                ), row=2, col=1)
                fig_beta.add_hline(y=12, line_dash="dash", line_color=AMBER,
                                   annotation_text="Vol crush (<12%) → max protection",
                                   row=2, col=1)

            fig_beta.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=420,
                margin=dict(l=0,r=0,t=10,b=0),
                legend=dict(orientation="h", y=-0.12),
            )
            fig_beta.update_xaxes(gridcolor="#222")
            fig_beta.update_yaxes(gridcolor="#222")
            fig_beta.update_yaxes(title_text="Beta",  row=1, col=1)
            fig_beta.update_yaxes(title_text="Vol %", row=2, col=1)
            st.plotly_chart(fig_beta, width="stretch")
            st.caption("Beta hedge fires when |beta| > 0.10, shorting the index to restore market neutrality. "
                       "Tail hedge is always active, sized largest when vol is below 12% (cheap protection).")
    else:
        st.info("Tail risk hedge data not in cache — run the pipeline to populate.")

    # ── ML filter summary ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ML Signal Filter Summary")
    ml_results = cache.get("ml_results")
    ml_results = ml_results if isinstance(ml_results, dict) else {}

    if ml_results.get("_status") == "sklearn_missing":
        st.warning(
            "**scikit-learn is not installed** — the ML signal filter was skipped during the pipeline run.\n\n"
            "The ML filter uses a Random Forest classifier to score each trade signal before it is executed. "
            "It learns from historical signal outcomes and suppresses low-confidence signals, "
            "typically filtering 20–40% of raw signals and improving the signal-to-noise ratio.\n\n"
            "**To enable it:**\n"
            "```\npip install scikit-learn\n```\n"
            "Then re-run the pipeline. Results will appear here automatically."
        )
    elif ml_results and any(not k.startswith("_") for k in ml_results):
        rows = []
        for tk, res in ml_results.items():
            if tk.startswith("_"):
                continue
            rows.append({
                "Ticker":      tk,
                "Signals In":  res.get("n_original", 0),
                "Signals Out": res.get("n_kept", 0),
                "Filtered":    res.get("n_suppressed", 0),
                "Filter Rate": f"{res.get('filter_rate', 0)*100:.0f}%",
            })
        df_ml = pd.DataFrame(rows)
        df_show(fsel(df_ml), key="tbl_ml_filter", hide_index=True)

        # Feature importances for first trained ticker
        first = next((v for k, v in ml_results.items() if not k.startswith("_")), {})
        imps  = first.get("train_result", {}).get("importances")
        if imps is not None and not imps.empty:
            top_imps = imps.head(10)
            fig_imp  = px.bar(x=top_imps.values, y=top_imps.index, orientation="h",
                              title="Top 10 ML Feature Importances",
                              labels={"x": "Importance", "y": "Feature"})
            fig_imp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e7e9ee"), height=320,
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig_imp, width="stretch")
            st.caption(
                "Features the Random Forest relies on most when deciding whether to take a signal. "
                "vol_ features = volatility context, ret_ features = recent momentum, rsi = overbought/oversold state."
            )
    else:
        st.info("ML filter results not in cache — run the pipeline to populate.")


# ──────────────────────────────────────────────────────────
#  TAB 6 — LIVE BROKER (Interactive Brokers, read-only)
# ──────────────────────────────────────────────────────────
with tab6:
    st.markdown("<div class='section-header'>📡 Live Broker — Account & Positions</div>",
                unsafe_allow_html=True)
    st.caption("Read-only snapshot from IB Gateway/TWS. Turn on **🔴 Live refresh** "
               "in the sidebar to stream it on an interval.")

    connect = st.checkbox("Connect to Interactive Brokers", value=False,
                          help="Requires Gateway/TWS running with the API enabled.")
    if not connect:
        st.info("Enable the checkbox to pull live account state. "
                "Nothing connects until you do.")
    else:
        from data_loader import IBConfig
        import config
        try:
            import live_broker
            state = live_broker.fetch_account_state(IBConfig(**config.IB))
        except Exception as e:
            state = {"connected": False, "error": str(e)}

        if not state.get("connected"):
            st.error(f"Not connected ({state.get('account','?')} port "
                     f"{state.get('port','?')}): {state.get('error','unknown error')}")
            st.caption("Checks: Gateway running & logged in · API socket clients enabled · "
                       "port matches config.IB · 'Read-Only API' may stay ON for this view.")
        else:
            badge = "🟢 PAPER" if state["account"] == "PAPER" else "🔴 LIVE"
            st.markdown(f"**{badge}** · port {state['port']}")
            m1, m2, m3, m4 = st.columns(4)
            def _money(v): return f"${v:,.0f}" if isinstance(v, (int, float)) else "—"
            with m1: st.metric("Net Liq", _money(state.get("nav")))
            with m2: st.metric("Cash", _money(state.get("cash")))
            with m3:
                up = state.get("unrealized_pnl")
                st.metric("Unrealized P&L", _money(up),
                          delta=(round(up, 0) if isinstance(up, (int, float)) else None))
            with m4:
                rp = state.get("realized_pnl")
                st.metric("Realized P&L", _money(rp),
                          delta=(round(rp, 0) if isinstance(rp, (int, float)) else None))

            positions = state.get("positions") or []
            st.markdown("#### Open Positions")
            if positions:
                df_show(pd.DataFrame(positions), key="tbl_live_positions", hide_index=True)
            else:
                st.caption("No open positions in the account.")

            # ── Target vs actual drift (what execution would do now) ──
            st.markdown("#### Target vs Actual")
            try:
                from execution_engine import build_target_weights, compute_target_shares
                weights = build_target_weights(cache)
                nav     = state.get("nav") or 100_000
                last_px = {t: float(prices_full[t].iloc[-1]) for t in prices_full.columns}
                tgt     = compute_target_shares(weights, nav, last_px)
                cur     = {p["Symbol"]: p["Qty"] for p in positions}
                syms    = sorted(set(tgt) | set(cur))
                if syms:
                    rows = [{"Symbol": s, "Target": int(tgt.get(s, 0)),
                             "Current": int(cur.get(s, 0)),
                             "Delta": int(tgt.get(s, 0)) - int(cur.get(s, 0))}
                            for s in syms]
                    drift = pd.DataFrame(rows)
                    drift = drift[drift["Delta"] != 0] if not drift.empty else drift
                    if drift.empty:
                        st.success("Account is at target — no rebalancing trades needed.")
                    else:
                        df_show(drift, key="tbl_target_drift", hide_index=True)
                        st.caption("Delta = shares the execution engine would BUY (+) / SELL (−) "
                                   "to reach the pipeline's target book. Review before arming orders.")
                else:
                    st.caption("No target positions in the current cache.")
            except Exception as e:
                st.caption(f"Target comparison unavailable: {e}")

    # ── Trade approvals (human gate: untick = the trade doesn't go) ─────
    st.markdown("---")
    st.markdown('<div class="section-header">🗳 Trade Approvals</div>',
                unsafe_allow_html=True)
    import json as _json, subprocess as _sp, sys as _sys
    _PENDING_F  = os.path.join(".nightly", "pending_orders.json")
    _APPROVED_F = os.path.join(".nightly", "approved_trades.json")

    # Health check + refresh proposals — both run isolated subprocesses (own
    # process = own event loop, so no Streamlit threading issue), synchronous
    # with a spinner. Health check is read-only; refresh re-runs the engine's
    # DRY-RUN to regenerate proposals from the current cache (places nothing).
    _hc1, _hc2 = st.columns(2)
    if _hc1.button("🩺  Run health check", width="stretch",
                   help="Read-only: Gateway/NAV, positions, today's fills, "
                        "proposals, kill switch, nightly status. Changes nothing."):
        with st.spinner("Running health check…"):
            try:
                _r = _sp.run([_sys.executable, "health_check.py"],
                             capture_output=True, text=True, timeout=60,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                  "PYTHONUTF8": "1"})
                st.session_state.health_out = _r.stdout or _r.stderr or "(no output)"
            except Exception as e:
                st.session_state.health_out = f"Health check failed: {e}"
    if _hc2.button("🔄  Refresh proposals", width="stretch",
                   help="Re-run the engine's dry-run to rebuild the proposal "
                        "list from the latest data. Places nothing; refreshes "
                        "the table below so you can tick today's trades."):
        with st.spinner("Refreshing proposals (dry-run, places nothing)…"):
            try:
                _sp.run([_sys.executable, "execution_engine.py"],
                        capture_output=True, text=True, timeout=120,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8",
                             "PYTHONUTF8": "1"})
            except Exception as e:
                st.warning(f"Refresh failed: {e}")
        st.rerun()
    if st.session_state.get("health_out"):
        with st.expander("Health check output", expanded=True):
            st.code(st.session_state.health_out)

    try:
        with open(_PENDING_F, encoding="utf-8") as _pf:
            _pending = _json.load(_pf)
    except Exception:
        _pending = {}

    _porders = _pending.get("orders", [])
    if _porders:
        try:
            _age_h = (pd.Timestamp.now()
                      - pd.Timestamp(_pending.get("generated"))).total_seconds() / 3600
            if _age_h > 20:
                st.warning(f"These proposals are {int(_age_h)}h old — click "
                           "**🔄 Refresh proposals** above to rebuild them from "
                           "the latest data before ticking (or they refresh at "
                           "the 15:45 run).")
        except Exception:
            pass
        st.caption(f"Proposed {_pending.get('generated', '?')} · regime "
                   f"**{_pending.get('regime', '?')}** · NAV "
                   f"${float(_pending.get('nav', 0)):,.0f} · profile "
                   f"**{('🚀 ' if _pending.get('risk_profile') == 'growth' else '🛡 ')}"
                   f"{str(_pending.get('risk_profile', 'conservative')).upper()}**. "
                   "🛡 **Protection rows run automatically** (even if you "
                   "never open this app) — untick one to veto that action "
                   "for the next run. **Strategy rows transmit only if "
                   "ticked** — tick nothing and nothing trades that day.")
        _adf = pd.DataFrame(_porders)
        _prot = _adf.get("protective", pd.Series([False] * len(_adf)))
        # Protection defaults ON (auto); strategy trades default OFF (opt-in)
        _adf.insert(0, "Allow", [bool(x) for x in _prot])
        _adf["category"] = [("🛡 " + c) if p else c for c, p in
                            zip(_adf.get("category", "—"), _prot)]
        # Overlay any still-valid saved decisions
        try:
            with open(_APPROVED_F, encoding="utf-8") as _af:
                _appr = _json.load(_af)
            _dec = {(d["ticker"], d["action"]): bool(d.get("allow", False))
                    for d in _appr.get("decisions", [])}
            _adf["Allow"] = [
                _dec.get((r["ticker"], r["action"]), r["Allow"])
                for _, r in _adf.iterrows()]
        except Exception:
            pass
        _cols = {"Allow": "Allow", "category": "Category", "ticker": "Ticker",
                 "action": "Action", "quantity": "Shares",
                 "est_price": "Est. price", "est_notional": "Est. $",
                 "weight_pct": "Weight %", "strategies": "Strategy",
                 "why": "Justification"}
        _adf = _adf[[c for c in _cols if c in _adf.columns]].rename(columns=_cols)
        _edited = st.data_editor(
            _adf, key="approval_editor", hide_index=True, width="stretch",
            disabled=[c for c in _adf.columns if c != "Allow"],
            column_config={"Allow": st.column_config.CheckboxColumn(
                "Allow", help="Strategy rows: tick to trade. 🛡 rows: untick "
                              "to veto the protective action.")})
        if st.session_state.pop("approve_all_done", False):
            st.success("✅ All proposed trades approved — every tick above "
                       "reflects it. They transmit at the next 15:45 run "
                       "(single-use, 36h expiry).")

        def _write_decisions(rows_df, allow_all=False):
            _payload = {"timestamp": __import__("datetime").datetime.now()
                        .isoformat(timespec="seconds"),
                        "decisions": [{"ticker": r["Ticker"],
                                       "action": r["Action"],
                                       "allow": True if allow_all
                                                else bool(r["Allow"]),
                                       "category": r.get("Category", "")}
                                      for _, r in rows_df.iterrows()]}
            os.makedirs(".nightly", exist_ok=True)
            with open(_APPROVED_F, "w", encoding="utf-8") as _af:
                _json.dump(_payload, _af, indent=1)

        _b1, _b2 = st.columns(2)
        if _b1.button("💾  Save decisions", width="stretch",
                      help="Save exactly the ticks as they are above."):
            _write_decisions(_edited)
            _n_ok = int(_edited["Allow"].sum())
            st.success(f"Saved: {_n_ok} allowed, {len(_edited) - _n_ok} held "
                       "back. Applies to the next 15:45 run (single-use, 36h "
                       "expiry). Protection you left ticked — or never "
                       "touched — runs automatically.")
        if _b2.button("✅  Approve ALL trades", width="stretch",
                      help="One click: allow every proposed row — all "
                           "strategy entries and protective exits. Same "
                           "single-use / 36h-expiry semantics as ticking "
                           "them individually."):
            _write_decisions(_adf, allow_all=True)
            st.session_state["approve_all_done"] = True
            st.rerun()
    else:
        st.caption("No proposed trades right now. Proposals appear here "
                   "after each engine run (15:45 task, Health_Check.bat or "
                   "`py -3.13 execution_engine.py`). If you do nothing: "
                   "strategy trades wait for your tick; protective exits "
                   "run automatically.")

    # ── Trade journal + account history (written by armed runs) ────────
    st.markdown("---")
    st.markdown('<div class="section-header">Trade Journal & Account History</div>',
                unsafe_allow_html=True)

    def _read_jsonl(path):
        try:
            with open(path, encoding="utf-8") as f:
                return [_json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            return []
        except Exception:
            return []

    _fills = _read_jsonl(os.path.join("reports", "trades_journal.jsonl"))
    _hist  = _read_jsonl(os.path.join("reports", "account_history.jsonl"))

    if _fills:
        _fdf = pd.DataFrame(_fills)
        _fdf["realized_pnl"] = pd.to_numeric(_fdf.get("realized_pnl"), errors="coerce")
        _fdf["commission"]   = pd.to_numeric(_fdf.get("commission"),   errors="coerce")
        jc1, jc2, jc3 = st.columns(3)
        jc1.metric("Fills recorded", len(_fdf))
        jc2.metric("Realized P&L (closed trades)",
                   f"${_fdf['realized_pnl'].dropna().sum():,.2f}")
        jc3.metric("Commissions paid",
                   f"${_fdf['commission'].dropna().sum():,.2f}")
        st.markdown("**Executed fills** (most recent first)")
        _show = _fdf.sort_values("timestamp", ascending=False).head(50)
        df_show(_show[[c for c in ("timestamp", "ticker", "side", "shares",
                                   "price", "commission", "realized_pnl",
                                   "account") if c in _show.columns]],
                key="tbl_trade_journal", hide_index=True)
    else:
        st.caption("No fills journaled yet — records appear here after the "
                   "first armed run that transmits orders (weekdays 15:45).")

    if _hist:
        _hdf = pd.DataFrame(_hist)
        _hdf["nav"] = pd.to_numeric(_hdf.get("nav"), errors="coerce")
        _hdf = _hdf.dropna(subset=["nav"])
        if not _hdf.empty:
            st.markdown("**Account value over time** (one point per engine run)")
            fig_nav = go.Figure(go.Scatter(
                x=_hdf["timestamp"], y=_hdf["nav"], mode="lines+markers",
                line=dict(color=MID_BLUE, width=2), name="NAV"))
            fig_nav.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(gridcolor="#2e3542", title="NAV ($)"),
                xaxis=dict(gridcolor="#2e3542"),
                font=dict(color="#e7e9ee"), height=260,
                margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_nav, width="stretch")
    else:
        st.caption("No account history yet — a snapshot is appended on every "
                   "connected engine run.")


# ──────────────────────────────────────────────────────────
#  TAB 7 — NIGHTLY AGENT (toggle, key, last run) — read/write only
# ──────────────────────────────────────────────────────────
with tab7:
    st.markdown('<div class="section-header">Nightly Agent</div>',
                unsafe_allow_html=True)
    st.caption(
        "Refresh fresh data → run the pipeline → summarise with Claude. The "
        "Windows task “QuantFin Nightly Agent” runs it weekdays at 18:30 when "
        "enabled. Run it on demand with the button below (or Night_Run.bat / "
        "`py -3.13 nightly_agent.py --run-now` from a terminal)."
    )
    try:
        import nightly_agent as _na
        _state = _na.load_state()

        with st.form("nightly_agent_form"):
            _c1, _c2 = st.columns(2)
            with _c1:
                _na_enabled = st.toggle("Enable nightly run",
                                        value=bool(_state.get("enabled", False)))
                _na_source = st.selectbox(
                    "Data source", ["ib", "yfinance"],
                    index=0 if _state.get("data_source", "ib") == "ib" else 1,
                    help="ib = IB Gateway (adjusted, prod path); yfinance = no Gateway needed.",
                )
            with _c2:
                _models = ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]
                _cur = _state.get("model", "claude-opus-4-8")
                _na_model = st.selectbox(
                    "Summary model", _models,
                    index=_models.index(_cur) if _cur in _models else 0,
                )
                _has_key = bool(_na.get_api_key())
                _na_key = st.text_input(
                    "Anthropic API key " +
                    ("(set ✓ — leave blank to keep)" if _has_key else "(not set)"),
                    value="", type="password",
                )
            _saved = st.form_submit_button("💾  Save settings")

        if _saved:
            _state["enabled"] = _na_enabled
            _state["data_source"] = _na_source
            _state["model"] = _na_model
            _na.save_state(_state)
            if _na_key.strip():
                _na.set_api_key(_na_key.strip())
            st.success("Saved." + (" Key updated." if _na_key.strip() else ""))

        # ── Run it now (dashboard-triggered collection) ──────────────
        st.markdown("---")
        _gw_up = gateway_status()
        st.markdown(
            "**Run it now** — " +
            ("🟢 Gateway logged in: the pull will be **fresh IB data**."
             if _gw_up else
             "🔴 Gateway not detected: runs on **cached data** (still works — "
             "log into Gateway first if you want fresh bars).")
        )

        _dash_log = os.path.join(".nightly", "dashboard_run.log")
        _proc     = st.session_state.get("nightly_proc")
        _running  = _proc is not None and _proc.poll() is None

        if _running:
            st.info("🌙 Collection running (takes a few minutes)… toggle "
                    "**🔴 Live refresh** in the sidebar to watch, or press "
                    "**↻ Refresh now**.")
        else:
            if st.button("🌙  Run collection now", width="stretch"):
                import sys as _sys, subprocess as _sp
                os.makedirs(".nightly", exist_ok=True)
                _fh = open(_dash_log, "w", encoding="utf-8")
                _env = {**os.environ,
                        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                st.session_state.nightly_proc = _sp.Popen(
                    [_sys.executable, "nightly_agent.py", "--run-now"],
                    stdout=_fh, stderr=_sp.STDOUT, env=_env,
                    creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0),
                )
                st.session_state.nightly_log_fh = _fh   # keep handle alive
                st.rerun()
            if _proc is not None:                       # finished this session
                _rc = _proc.poll()
                (st.success if _rc == 0 else st.error)(
                    f"Dashboard-triggered run finished (exit code {_rc}).")

        if os.path.exists(_dash_log):
            with st.expander("Run log (dashboard-triggered)", expanded=_running):
                try:
                    with open(_dash_log, encoding="utf-8", errors="replace") as _lf:
                        _tail = _lf.read()[-3000:]
                    st.code(_tail or "…starting…")
                except Exception:
                    st.caption("Log not readable yet.")

        st.markdown("---")
        st.markdown(f"**Status** — last run: `{_state.get('last_run')}` "
                    f"({_state.get('last_status')})")

        _summaries = sorted(_na.REPORTS_DIR.glob("*/summary.md"))
        if _summaries:
            st.markdown(f"**Latest briefing** — `{_summaries[-1].parent.name}`")
            st.markdown(_summaries[-1].read_text(encoding="utf-8", errors="replace"))
        else:
            st.caption("No nightly runs yet.")
    except Exception as _na_err:
        st.error(f"Nightly Agent panel unavailable: {_na_err}")


# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#555;font-size:12px;'>"
    "Quantitative Trading System Dashboard  |  v2.0  |  Research use only"
    "</div>", unsafe_allow_html=True)

# ── Live auto-refresh ─────────────────────────────────────
# When the Live toggle is on, sleep then rerun. load_cache() reads the file
# fresh each run, so the whole view updates whenever pipeline_cache.pkl changes
# (e.g. a scheduled/background pipeline run) — and any live broker panel added
# later refreshes on the same tick. Widget state persists across reruns, so the
# toggle stays on.
if live_mode:
    import time as _t
    _t.sleep(refresh_secs)
    st.rerun()
