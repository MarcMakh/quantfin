"""
console_display.py
==================
All console output formatting for the quantitative trading pipeline.

Uses the Rich library for coloured, structured terminal output.
Every section of the pipeline has a dedicated display function.
main.py calls these functions — no print() statements needed there.

Colour scheme
-------------
Navy / Blue  : section headers, neutral information
Green        : positive metrics, passes, good signals
Yellow       : warnings, moderate values, watchlist
Red          : failures, stop losses, high risk, negative metrics
Cyan         : data values, ticker names
Magenta      : regime labels
White        : body text
"""

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.rule import Rule
from rich.padding import Padding
from rich import box as rbox

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────

def _fmt(val, decimals=3, pct=False, signed=False) -> str:
    """Format a numeric value cleanly."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if pct:
        return f"{val:.1%}"
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"

def _colour_sharpe(val) -> str:
    try:
        v = float(val)
        if v >= 1.5:  return f"[bold green]{v:.3f}[/]"
        if v >= 0.8:  return f"[green]{v:.3f}[/]"
        if v >= 0.3:  return f"[yellow]{v:.3f}[/]"
        return f"[red]{v:.3f}[/]"
    except:
        return str(val)

def _colour_dd(val) -> str:
    try:
        v = float(val)
        if v >= -0.05: return f"[green]{v:.1%}[/]"
        if v >= -0.15: return f"[yellow]{v:.1%}[/]"
        return f"[red]{v:.1%}[/]"
    except:
        return str(val)

def _colour_pval(val) -> str:
    try:
        v = float(val)
        if v < 0.01:  return f"[bold green]{v:.4f}[/]"
        if v < 0.05:  return f"[green]{v:.4f}[/]"
        if v < 0.10:  return f"[yellow]{v:.4f}[/]"
        return f"[red]{v:.4f}[/]"
    except:
        return str(val)

def _colour_regime(regime: str) -> str:
    mapping = {
        "MEAN_REVERTING": "[bold cyan]MEAN_REVERTING[/]",
        "TRENDING":       "[bold magenta]TRENDING[/]",
        "HIGH_VOL":       "[bold red]HIGH_VOL[/]",
        "LOW_VOL":        "[bold green]LOW_VOL[/]",
        "UNKNOWN":        "[dim]UNKNOWN[/]",
    }
    return mapping.get(str(regime), f"[white]{regime}[/]")

def _bar(val, max_val=1.0, width=12, colour="cyan") -> str:
    try:
        frac  = min(max(float(val) / float(max_val), 0), 1)
        filled = int(frac * width)
        return f"[{colour}]{'█' * filled}{'░' * (width - filled)}[/]"
    except:
        return ""

# Cohesive neon-ish gradient used for banners and headers.
_GRADIENT = ["#00e5ff", "#22d3ee", "#38bdf8", "#3b82f6",
             "#6366f1", "#8b5cf6", "#a855f7", "#d946ef"]

def _gradient_text(s: str, bold: bool = True) -> Text:
    """Spread a colour gradient across the characters of a string."""
    t = Text()
    n = max(1, len(s))
    style_pre = "bold " if bold else ""
    for i, ch in enumerate(s):
        colour = _GRADIENT[int(i / n * len(_GRADIENT)) % len(_GRADIENT)]
        t.append(ch, style=f"{style_pre}{colour}")
    return t

# Per-section accent icons + colours for a livelier, scannable header.
_SECTION_STYLE = {
    "blue":    ("◆", "#38bdf8"),
    "green":   ("✦", "#22c55e"),
    "magenta": ("◈", "#a855f7"),
    "red":     ("✖", "#ef4444"),
    "cyan":    ("◆", "#06b6d4"),
}

def _section(title: str, colour: str = "bold blue"):
    console.print()
    key   = colour.replace("bold", "").strip()
    icon, accent = _SECTION_STYLE.get(key, ("◆", "#38bdf8"))
    label = Text()
    label.append(f"{icon} ", style=f"bold {accent}")
    label.append(title, style=f"bold {accent}")
    label.append(f" {icon}", style=f"bold {accent}")
    console.rule(label, style=accent, characters="═")


# ── Stage 1: Data Load ────────────────────────────────────────────────────

def show_data_load(tickers, prices: pd.DataFrame, mode: str):
    _section("STAGE 1 — DATA LOAD", "bold blue")
    t = Table(box=rbox.SIMPLE, show_header=True, header_style="bold blue",
              show_edge=False, pad_edge=False)
    t.add_column("Property", style="dim", width=22)
    t.add_column("Value",    style="cyan")

    t.add_row("Source",         mode.upper())
    t.add_row("Tickers loaded", str(len(prices.columns)))
    t.add_row("Trading days",   str(len(prices)))
    t.add_row("Date range",
              f"{prices.index[0].date()} → {prices.index[-1].date()}")
    t.add_row("Universe size",  str(len(tickers)))

    missing = [t for t in tickers if t not in prices.columns]
    t.add_row("Missing tickers",
              f"[yellow]{len(missing)}[/]" if missing else "[green]None[/]")

    console.print(t)
    console.print(f"  [dim]Tickers:[/] [cyan]{' '.join(prices.columns.tolist())}[/]")


# ── Stage 2: Regime Detection ─────────────────────────────────────────────

def show_regime(regime_result: dict, adaptive: dict):
    _section("STAGE 2 — REGIME DETECTION", "bold blue")

    primary = regime_result.get("primary_regime", "UNKNOWN")
    metrics = regime_result.get("metrics", {})
    all_reg = regime_result.get("all_regimes", [])

    t = Table(box=rbox.SIMPLE, show_header=False, show_edge=False, pad_edge=False)
    t.add_column("Label", style="dim", width=22)
    t.add_column("Value")

    t.add_row("Primary regime",   _colour_regime(str(primary)))
    t.add_row("All signals",
              " | ".join(_colour_regime(str(r)) for r in all_reg) if all_reg else "[dim]none[/]")
    t.add_row("Annualised vol",
              f"[red]{metrics.get('ann_vol','—'):.1%}[/]"
              if isinstance(metrics.get('ann_vol'), float) and metrics['ann_vol'] > 0.25
              else f"[green]{metrics.get('ann_vol','—'):.1%}[/]"
              if isinstance(metrics.get('ann_vol'), float) else "—")
    t.add_row("ADX proxy",        f"{_fmt(metrics.get('adx_proxy'), 3)}")
    t.add_row("Hurst exponent",   f"{_fmt(metrics.get('hurst'), 3)}")

    pe = metrics.get("perm_entropy")
    if pe is not None:
        colour = "green" if pe > 0.92 else "yellow" if pe > 0.82 else "magenta"
        t.add_row("Perm. entropy", f"[{colour}]{pe:.4f}[/]")

    console.print(t)

    # Adaptive parameters
    if adaptive:
        console.print(f"\n  [dim]Adaptive parameters (sample):[/]")
        mr = adaptive.get("mean_reversion", {})
        items = [(k, v) for k, v in mr.items()][:4]
        row_parts = "  ".join(f"[dim]{k}=[/][cyan]{v}[/]" for k, v in items)
        console.print(f"  {row_parts}")


# ── Wave A: Screener ──────────────────────────────────────────────────────

def show_screener(screen_result, coint_results):
    _section("WAVE A — SCREENER + COINTEGRATION", "bold blue")

    # Cointegration table
    if coint_results is not None and not coint_results.empty:
        t = Table(title="Cointegrated Pairs", box=rbox.SIMPLE_HEAD,
                  header_style="bold cyan", show_edge=False)
        for col in coint_results.columns:
            t.add_column(str(col), no_wrap=True)
        for _, row in coint_results.iterrows():
            cells = []
            for col in coint_results.columns:
                val = row[col]
                if col in ("pvalue", "coint_pvalue", "adf_pvalue"):
                    cells.append(_colour_pval(val))
                elif col in ("half_life",):
                    cells.append(f"[cyan]{_fmt(val,1)}d[/]")
                elif col in ("hurst",):
                    c = "green" if isinstance(val,float) and val < 0.45 else "yellow"
                    cells.append(f"[{c}]{_fmt(val,3)}[/]")
                else:
                    cells.append(str(val))
            t.add_row(*cells)
        console.print(t)
    else:
        console.print("  [yellow]No cointegrated pairs found.[/]")


# ── Backtest report helper ────────────────────────────────────────────────

def _show_backtest_report(report: dict, title: str = "Backtest Report"):
    if not report:
        return
    key_metrics = [
        ("Sharpe Ratio",   "sharpe_ratio",   _colour_sharpe),
        ("Sortino Ratio",  "sortino_ratio",  lambda v: f"[cyan]{_fmt(v)}[/]"),
        ("Calmar Ratio",   "calmar_ratio",   lambda v: f"[cyan]{_fmt(v)}[/]"),
        ("Max Drawdown",   "max_drawdown",   _colour_dd),
        ("Total Return",   "total_return",
         lambda v: f"[green]{v:.1%}[/]" if isinstance(v,float) and v>0
                   else f"[red]{v:.1%}[/]" if isinstance(v,float) else str(v)),
        ("Win Rate",       "win_rate",
         lambda v: f"[green]{v:.1%}[/]" if isinstance(v,float) and v>0.5
                   else f"[yellow]{v:.1%}[/]" if isinstance(v,float) else str(v)),
        ("Total Trades",   "total_trades",   lambda v: f"[cyan]{v}[/]"),
        ("Profit Factor",  "profit_factor",
         lambda v: f"[green]{_fmt(v)}[/]" if isinstance(v,float) and v>1.5
                   else f"[yellow]{_fmt(v)}[/]" if isinstance(v,float) else str(v)),
    ]
    t = Table(title=title, box=rbox.SIMPLE, show_header=False,
              show_edge=False, pad_edge=False, min_width=45)
    t.add_column("Metric", style="dim", width=20)
    t.add_column("Value")
    for label, key, fmt in key_metrics:
        val = report.get(key)
        if val is not None:
            t.add_row(label, fmt(val))
    console.print(t)


# ── Wave B: Individual Strategies ─────────────────────────────────────────

def show_mean_reversion(mr_result: dict):
    _section("MEAN REVERSION", "cyan")
    if not mr_result:
        console.print("  [yellow]No pairs passed filters.[/]")
        return
    summary = mr_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Signal Summary", max_rows=8)
    report = mr_result.get("report", {})
    if report:
        _show_backtest_report(report, "Best Pair Backtest")


def show_momentum(mom_result: dict):
    _section("MOMENTUM", "cyan")
    if not mom_result:
        console.print("  [yellow]No momentum signals.[/]")
        return
    summary = mom_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Momentum Signals", max_rows=8)
    cs = mom_result.get("cs_ranks")
    if cs is not None and not cs.empty:
        _show_df_table(cs, "Cross-Sectional Ranking", max_rows=8)
    report = mom_result.get("report", {})
    if report:
        _show_backtest_report(report, "Momentum Backtest")


def show_pairs_trading(pt_result: dict):
    _section("PAIRS TRADING", "cyan")
    if not pt_result:
        console.print("  [yellow]No pairs passed filters.[/]")
        return
    summary = pt_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Pairs Scan", max_rows=8)
    report = pt_result.get("report", {})
    if report:
        _show_backtest_report(report, "Best Pair Backtest")


def show_volatility(vol_result: dict):
    _section("VOLATILITY STRATEGY", "cyan")
    if not vol_result:
        console.print("  [yellow]Vol strategy unavailable.[/]")
        return
    summary = vol_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Vol Signals", max_rows=6)
    surface = vol_result.get("vol_surface")
    if surface is not None and not surface.empty:
        _show_df_table(surface, "Volatility Surface", max_rows=6)
    report = vol_result.get("report", {})
    if report:
        _show_backtest_report(report, "Vol Backtest")


def show_stat_arb(sa_result: dict):
    _section("STATISTICAL ARBITRAGE", "cyan")
    if not sa_result:
        console.print("  [yellow]Stat arb unavailable.[/]")
        return

    # Johansen result
    joh = sa_result.get("johansen", {})
    if joh:
        rank   = joh.get("rank", 0)
        passes = joh.get("passes", False)
        msg    = joh.get("message", "")
        colour = "green" if passes else "yellow"
        console.print(f"  [dim]Johansen:[/] [{colour}]rank={rank}  "
                      f"{'PASS' if passes else 'FAIL'}[/]  [dim]{msg}[/]")

    summary = sa_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Residual Analysis", max_rows=8)

    basket = sa_result.get("basket", {})
    if basket and basket.get("long_legs"):
        t = Table(box=rbox.SIMPLE, show_header=False, show_edge=False)
        t.add_column("", style="dim", width=16)
        t.add_column("")
        t.add_row("Long legs",     "[green]" + " ".join(basket["long_legs"]) + "[/]")
        t.add_row("Short legs",    "[red]"   + " ".join(basket["short_legs"]) + "[/]")
        t.add_row("Gross exposure",f"[cyan]{basket.get('gross_exposure', 0):.2f}x[/]")
        t.add_row("Weight source", f"[dim]{basket.get('weight_source','—')}[/]")
        console.print(t)

    report = sa_result.get("report", {})
    if report:
        _show_backtest_report(report, "Stat Arb Backtest")


def show_expanded_mr(emr_result: dict):
    _section("EXPANDED MEAN REVERSION", "cyan")
    if not emr_result:
        console.print("  [yellow]Expanded MR unavailable.[/]")
        return
    summary = emr_result.get("single_asset_summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Single Asset Signals", max_rows=8)
    pairs = emr_result.get("pairs_summary")
    if pairs is not None and not pairs.empty:
        _show_df_table(pairs, "Pairs Signals", max_rows=6)
    report = emr_result.get("report", {})
    if report:
        _show_backtest_report(report, "Expanded MR Backtest")


def show_calendar_spread(cal_result: dict):
    _section("CALENDAR SPREAD", "cyan")
    if not cal_result:
        console.print("  [yellow]No tickers passed OU filters.[/]")
        return
    summary = cal_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Calendar Spread Signals", max_rows=6)
    report = cal_result.get("report", {})
    if report:
        _show_backtest_report(report, "Calendar Spread Backtest")


def show_carry(car_result: dict):
    _section("CARRY STRATEGY", "cyan")
    if not car_result:
        console.print("  [yellow]Carry strategy unavailable.[/]")
        return
    summary = car_result.get("summary")
    if summary is not None and not summary.empty:
        _show_df_table(summary, "Carry Signals", max_rows=8)
    report = car_result.get("report", {})
    if report:
        _show_backtest_report(report, "Carry Backtest")


def show_markov(markov_result: dict):
    _section("MARKOV REGIME MODEL", "cyan")
    if not markov_result:
        console.print("  [yellow]Markov model unavailable.[/]")
        return

    # Steady-state probabilities
    ss = markov_result.get("steady_state", {})
    soj = markov_result.get("sojourn_times", {})
    if ss is not None and len(ss) > 0:
        t = Table(title="Steady-State & Sojourn", box=rbox.SIMPLE_HEAD,
                  header_style="bold cyan", show_edge=False)
        t.add_column("Regime",   width=20)
        t.add_column("Prob",     width=10)
        t.add_column("Avg Days", width=12)
        t.add_column("Bar",      width=16)
        for regime, prob in ss.items():
            t.add_row(
                _colour_regime(str(regime)),
                f"{prob:.1%}",
                f"{soj.get(regime, 0):.1f}d",
                _bar(prob, 1.0, 14, "cyan"),
            )
        console.print(t)

    # Checkpoints
    checkpoints = markov_result.get("checkpoints", {})
    if checkpoints:
        t2 = Table(title="Regime Forecast (next 63 days)", box=rbox.SIMPLE_HEAD,
                   header_style="bold cyan", show_edge=False)
        t2.add_column("Horizon",     width=12)
        t2.add_column("Most Likely", width=20)
        t2.add_column("Probability", width=12)
        for day_key, ck in checkpoints.items():
            t2.add_row(
                f"[dim]{day_key}[/]",
                _colour_regime(str(ck.get("most_likely", "—"))),
                f"{ck.get('probability', 0):.1%}",
            )
        console.print(t2)

    tr = markov_result.get("transition_risk")
    if tr is not None:
        colour = "red" if tr > 0.7 else "yellow" if tr > 0.4 else "green"
        console.print(f"\n  [dim]Transition risk (≥1 change in 63d):[/] "
                      f"[{colour}]{tr:.1%}[/]")


def show_macro(macro_result: dict):
    _section("MACRO OVERLAY", "cyan")
    if not macro_result:
        console.print("  [yellow]Macro overlay unavailable.[/]")
        return

    prob   = macro_result.get("regime_shift_probability", 0)
    next_r = macro_result.get("likely_next_regime", "—")
    conf   = macro_result.get("confidence", 0)
    reduce = macro_result.get("should_reduce_risk", False)

    p_colour = "red" if prob > 0.6 else "yellow" if prob > 0.35 else "green"
    t = Table(box=rbox.SIMPLE, show_header=False, show_edge=False)
    t.add_column("", style="dim", width=28)
    t.add_column("")
    t.add_row("Regime shift probability",
              f"[{p_colour}]{prob:.1%}[/]  {_bar(prob, 1.0, 12, p_colour)}")
    t.add_row("Likely next regime",  _colour_regime(str(next_r)))
    t.add_row("Confidence",          f"{conf:.1%}")
    t.add_row("Should reduce risk",
              "[bold red]YES[/]" if reduce else "[green]NO[/]")
    console.print(t)

    # Signal scores
    scores = macro_result.get("signal_scores", {})
    if scores:
        t2 = Table(title="Signal Scores", box=rbox.SIMPLE_HEAD,
                   header_style="bold cyan", show_edge=False)
        t2.add_column("Signal",    width=30)
        t2.add_column("Score",     width=8)
        t2.add_column("Bar",       width=16)
        max_score = max(scores.values()) if scores else 1
        for sig, score in sorted(scores.items(), key=lambda x: -x[1]):
            colour = "red" if score > 0.6 else "yellow" if score > 0.3 else "green"
            t2.add_row(sig,
                       f"[{colour}]{score:.3f}[/]",
                       _bar(score, max(max_score, 1.0), 14, colour))
        console.print(t2)

    # Allocation tilts
    tilts = macro_result.get("allocation_tilts", {})
    if tilts:
        t3 = Table(title="Allocation Tilts", box=rbox.SIMPLE_HEAD,
                   header_style="bold cyan", show_edge=False)
        t3.add_column("Strategy", width=28)
        t3.add_column("Tilt",     width=10)
        for k, v in tilts.items():
            colour = "green" if v > 1 else "red" if v < 1 else "dim"
            t3.add_row(k, f"[{colour}]{v:.2f}x[/]")
        console.print(t3)


def show_tail_risk(tail_result: dict):
    _section("TAIL RISK HEDGE", "cyan")
    if not tail_result:
        console.print("  [yellow]Tail hedge unavailable.[/]")
        return
    rep = tail_result.get("report", tail_result)
    t = Table(box=rbox.SIMPLE, show_header=False, show_edge=False)
    t.add_column("", style="dim", width=28)
    t.add_column("")
    beta = rep.get("current_beta", 0)
    b_col = "red" if abs(beta) > 0.3 else "yellow" if abs(beta) > 0.1 else "green"
    t.add_row("Current portfolio beta",
              f"[{b_col}]{beta:+.3f}[/]")
    t.add_row("Current hedge size",
              f"[cyan]{rep.get('current_hedge_size', 0):.1%}[/]")
    t.add_row("% time hedged",
              f"{rep.get('pct_time_hedged', 0):.1%}")
    t.add_row("Avg hedge size",
              f"{rep.get('avg_hedge_size', 0):.1%}")
    t.add_row("Max hedge applied",
              f"[red]{rep.get('max_hedge', 0):.1%}[/]")
    console.print(t)


# ── Wave C: Validation ────────────────────────────────────────────────────

def show_walk_forward(wfo_result: dict):
    _section("WAVE C — WALK-FORWARD OPTIMISATION", "bold blue")
    if not wfo_result:
        console.print("  [yellow]Not enough data for walk-forward windows.[/]")
        return

    # New shape: {strategy_name: result}. Old shape: a single result dict
    # (has "avg_efficiency"). Handle both for backward compatibility.
    if "avg_efficiency" not in wfo_result and all(
        isinstance(v, dict) for v in wfo_result.values()
    ):
        for name, res in wfo_result.items():
            console.print(f"\n  [bold white]── {name} ──[/]")
            if not res:
                console.print("    [yellow]Not enough data for windows.[/]")
            else:
                _show_one_walk_forward(res)
        return

    _show_one_walk_forward(wfo_result)


def _show_one_walk_forward(wfo_result: dict):
    eff  = wfo_result.get("avg_efficiency")
    rate = wfo_result.get("pass_rate", 0)
    win  = wfo_result.get("recommended_window")

    eff_colour  = "green" if eff and eff > 0.5 else "yellow" if eff else "red"
    rate_colour = "green" if rate > 0.6 else "yellow" if rate > 0.4 else "red"

    t = Table(box=rbox.SIMPLE, show_header=False, show_edge=False)
    t.add_column("", style="dim", width=24)
    t.add_column("")
    t.add_row("Avg efficiency",
              f"[{eff_colour}]{_fmt(eff)}[/]" if eff else "[dim]—[/]")
    t.add_row("Pass rate",
              f"[{rate_colour}]{rate:.0%}[/]")
    t.add_row("Recommended window",
              f"[cyan]{win}[/]" if win else "[dim]—[/]")
    console.print(t)

    # Parameter stability
    stability = wfo_result.get("stability", {})
    if stability:
        t2 = Table(title="Parameter Stability", box=rbox.SIMPLE_HEAD,
                   header_style="bold cyan", show_edge=False)
        t2.add_column("Parameter", width=24)
        t2.add_column("Mean",      width=10)
        t2.add_column("Std",       width=10)
        t2.add_column("Status",    width=12)
        for param, stats in stability.items():
            stable = stats.get("stable", True)
            t2.add_row(
                param,
                f"{stats.get('mean','—')}",
                f"{stats.get('std','—')}",
                "[green]Stable[/]" if stable else "[yellow]Unstable[/]",
            )
        console.print(t2)

    # Recommended params — the optimiser returns the fitted strategy params
    # DATACLASS (not a dict). This path was never reached before the T-bill
    # sweep fix because no window ever validated (recommended_params=None).
    rec = wfo_result.get("recommended_params", {})
    if rec:
        if not isinstance(rec, dict):
            import dataclasses
            rec = (dataclasses.asdict(rec) if dataclasses.is_dataclass(rec)
                   else vars(rec))
        # Show only the tuned (grid) parameters when known — the full
        # dataclass carries ~20 untuned fields of noise.
        grid_keys = (wfo_result.get("param_stability")
                     or wfo_result.get("stability") or {})
        if grid_keys:
            rec = {k: v for k, v in rec.items() if k in grid_keys} or rec
        console.print("  [dim]Recommended params:[/] " +
                      "  ".join(f"[cyan]{k}[/]=[white]{v}[/]"
                                for k, v in rec.items()))


def show_monte_carlo(mc_results: dict):
    _section("MONTE CARLO STRESS TEST", "bold blue")
    if not mc_results:
        console.print("  [yellow]No Monte Carlo results.[/]")
        return

    for strat, mc in mc_results.items():
        try:
            base   = mc.get("base", {})
            stress = mc.get("stress", {})
            test   = mc.get("sharpe_test", {})

            pval   = test.get("p_value")
            interp = test.get("interpretation", "—")
            p_col  = "green" if pval and pval < 0.05 else "yellow" if pval and pval < 0.10 else "red"

            t = Table(title=f"[cyan]{strat}[/]", box=rbox.SIMPLE_HEAD,
                      header_style="bold", show_edge=False)
            t.add_column("Scenario",    width=12)
            t.add_column("Sharpe p05",  width=12)
            t.add_column("Sharpe p50",  width=12)
            t.add_column("Sharpe p95",  width=12)
            t.add_column("MaxDD p50",   width=12)

            def _mc_row(label, data):
                sr  = data.get("Sharpe_Ratio", {})
                dd  = data.get("Max_Drawdown", {})
                p50 = sr.get("p50", 0)
                col = "green" if p50 > 0.8 else "yellow" if p50 > 0.3 else "red"
                t.add_row(
                    label,
                    f"{_fmt(sr.get('p05'), 3)}",
                    f"[{col}]{_fmt(p50, 3)}[/]",
                    f"{_fmt(sr.get('p95'), 3)}",
                    _colour_dd(dd.get("p50")),
                )

            if base:   _mc_row("Base",   base)
            if stress: _mc_row("Stress", stress)

            t.add_section()
            t.add_row(
                "Significance",
                f"[{p_col}]p={_fmt(pval,4)}[/]",
                interp,
                "", "",
            )
            console.print(t)

        except Exception as e:
            console.print(f"  [yellow]{strat}: output unavailable ({e})[/]")


def show_ml_filter(ml_result: dict):
    _section("ML SIGNAL FILTER", "bold blue")
    if not ml_result:
        console.print("  [yellow]ML filter unavailable.[/]")
        return
    if ml_result.get("_status") == "sklearn_missing":
        console.print("  [yellow]scikit-learn not installed — "
                      "pip install scikit-learn[/]")
        return

    t = Table(title="Filter Results", box=rbox.SIMPLE_HEAD,
              header_style="bold cyan", show_edge=False)
    t.add_column("Ticker",    width=10)
    t.add_column("Original",  width=10)
    t.add_column("Kept",      width=8)
    t.add_column("Filtered",  width=10)
    t.add_column("Bar",       width=16)

    for ticker, res in ml_result.items():
        if ticker.startswith("_"):
            continue
        if not isinstance(res, dict):
            continue
        orig    = res.get("n_original", 0)
        kept    = res.get("n_kept", 0)
        filt    = orig - kept
        kept_pct = kept / orig if orig > 0 else 0
        colour  = "green" if kept_pct > 0.7 else "yellow"
        t.add_row(
            f"[cyan]{ticker}[/]",
            str(orig),
            f"[{colour}]{kept}[/]",
            f"[dim]{filt}[/]",
            _bar(kept_pct, 1.0, 14, colour),
        )
    console.print(t)

    # Top feature importances
    importances = ml_result.get("feature_importances", {})
    if importances:
        top = sorted(importances.items(), key=lambda x: -x[1])[:10]
        t2 = Table(title="Top Feature Importances", box=rbox.SIMPLE_HEAD,
                   header_style="bold cyan", show_edge=False)
        t2.add_column("Feature",    width=32)
        t2.add_column("Importance", width=10)
        t2.add_column("Bar",        width=16)
        max_imp = top[0][1] if top else 1
        for feat, imp in top:
            t2.add_row(feat,
                       f"{imp:.4f}",
                       _bar(imp, max_imp, 14, "cyan"))
        console.print(t2)


# ── Wave D: Portfolio Orchestrator ────────────────────────────────────────

def show_orchestrator(orch_result: dict, monitor: dict):
    _section("WAVE D — PORTFOLIO ORCHESTRATOR", "bold blue")
    if not orch_result:
        console.print("  [yellow]Orchestrator unavailable.[/]")
        return

    # Key is "primary_regime" (a MarketRegime enum) — reading "regime" made
    # this panel print UNKNOWN forever. Normalise enum → UPPER name for
    # _colour_regime's mapping.
    _r      = orch_result.get("primary_regime", orch_result.get("regime", "UNKNOWN"))
    regime  = getattr(_r, "name", str(_r)).upper()
    risk_sc = monitor.get("risk_score", 0) if monitor else 0
    risk_col = "red" if risk_sc > 70 else "yellow" if risk_sc > 40 else "green"

    # Header panel
    console.print(Panel(
        f"  Regime: {_colour_regime(str(regime))}   "
        f"Risk Score: [{risk_col}]{risk_sc}/100[/]",
        title="[bold]Portfolio Summary[/]",
        border_style="blue",
        expand=False,
    ))

    # Allocation table
    alloc = orch_result.get("allocation_table")
    if alloc is not None and not alloc.empty:
        t = Table(title="Capital Allocations", box=rbox.SIMPLE_HEAD,
                  header_style="bold cyan", show_edge=False)
        for col in alloc.columns:
            t.add_column(str(col), no_wrap=True)

        for _, row in alloc.iterrows():
            cells = []
            for col in alloc.columns:
                val = row[col]
                if "alloc" in col.lower() or "weight" in col.lower():
                    try:
                        v = float(val)
                        colour = "green" if v > 0.2 else "cyan" if v > 0.05 else "dim"
                        cells.append(f"[{colour}]{v:.1%}[/]")
                    except:
                        cells.append(str(val))
                elif "sharpe" in col.lower():
                    cells.append(_colour_sharpe(val))
                elif "drawdown" in col.lower() or "dd" in col.lower():
                    cells.append(_colour_dd(val))
                elif "active" in col.lower():
                    cells.append("[green]✓[/]" if val else "[dim]✗[/]")
                else:
                    cells.append(str(val))
            t.add_row(*cells)
        console.print(t)

    # High correlation warnings
    if monitor:
        high_corr = monitor.get("high_correlation_pairs", [])
        if high_corr:
            console.print("\n  [yellow]⚠  High Correlation Pairs:[/]")
            for pair in high_corr:
                if len(pair) >= 3:
                    console.print(f"    [yellow]{pair[0]} ↔ {pair[1]}: {pair[2]}[/]")

        adj = monitor.get("allocation_adjustments", [])
        if adj:
            console.print("\n  [dim]Allocation Adjustments:[/]")
            for a in adj:
                console.print(f"    [dim]{a}[/]")


# ── Final summary ─────────────────────────────────────────────────────────

def show_pipeline_complete(elapsed: float, cache_path: str):
    _section("PIPELINE COMPLETE", "bold green")
    body = Text()
    body.append("  ✓ ", style="bold #22c55e")
    body.append("Pipeline completed in ", style="white")
    body.append(f"{elapsed:.1f}s\n", style="bold #00e5ff")
    body.append("  ✓ ", style="bold #22c55e")
    body.append("Cache saved → ", style="white")
    body.append(f"{cache_path}\n", style="#22d3ee")
    body.append("  ▶ ", style="bold #a855f7")
    body.append("Dashboard: ", style="dim")
    body.append("streamlit run dashboard.py", style="bold #38bdf8")
    console.print(Panel(body, border_style="#22c55e", box=rbox.DOUBLE, expand=False,
                        title="[bold #22c55e]✦ DONE ✦[/]"))


_BANNER = r"""
 ██████  ██    ██  █████  ███    ██ ████████
██    ██ ██    ██ ██   ██ ████   ██    ██
██    ██ ██    ██ ███████ ██ ██  ██    ██
██ ▄▄ ██ ██    ██ ██   ██ ██  ██ ██    ██
 ██████   ██████  ██   ██ ██   ████    ██
    ▀▀
"""

def show_pipeline_start():
    console.print()
    banner = Text()
    for line in _BANNER.strip("\n").splitlines():
        banner.append_text(_gradient_text(line))
        banner.append("\n")
    banner.append("  M U L T I - S T R A T E G Y   T R A D I N G   P I P E L I N E",
                  style="bold #8b5cf6")
    console.print(Panel(banner, border_style="#38bdf8", box=rbox.DOUBLE,
                        padding=(1, 4), expand=False,
                        subtitle="[dim]starting…[/]"))


def show_wave_start(wave: str, description: str):
    console.print()
    label = Text()
    label.append("▸ ", style="bold #a855f7")
    label.append_text(_gradient_text(wave))
    if description:
        label.append(f"   {description}", style="dim italic")
    console.rule(label, style="#6366f1", characters="─")


def show_error(context: str, error: str):
    console.print(f"  [red]✗ {context}:[/] [dim]{error}[/]")


# ── Generic DataFrame table ───────────────────────────────────────────────

def _show_df_table(df: pd.DataFrame, title: str = "", max_rows: int = 10):
    if df is None or df.empty:
        return
    display = df.head(max_rows)
    t = Table(title=title, box=rbox.SIMPLE_HEAD,
              header_style="bold cyan", show_edge=False)
    for col in display.columns:
        t.add_column(str(col), no_wrap=True)
    for _, row in display.iterrows():
        cells = []
        for col in display.columns:
            val = row[col]
            col_l = str(col).lower()
            if col_l in ("sharpe", "sharpe_ratio"):
                cells.append(_colour_sharpe(val))
            elif "pvalue" in col_l or "p_val" in col_l:
                cells.append(_colour_pval(val))
            elif "drawdown" in col_l or "dd" in col_l:
                cells.append(_colour_dd(val))
            elif col_l in ("ticker", "asset", "pair", "y", "x"):
                cells.append(f"[cyan]{val}[/]")
            elif col_l in ("signal", "position"):
                try:
                    v = int(val)
                    cells.append("[green] LONG[/]"  if v > 0
                                 else "[red]SHORT[/]" if v < 0
                                 else "[dim] FLAT[/]")
                except:
                    cells.append(str(val))
            elif col_l in ("passed", "active", "regime_ok"):
                cells.append("[green]✓[/]" if val else "[red]✗[/]")
            else:
                cells.append(str(val) if not isinstance(val, float)
                             else f"{val:.3f}" if abs(val) < 1000 else f"{val:.0f}")
        t.add_row(*cells)
    if len(df) > max_rows:
        t.add_row(*[f"[dim]... {len(df)-max_rows} more[/]"] + [""] * (len(df.columns)-1))
    console.print(t)
