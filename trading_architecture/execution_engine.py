"""
execution_engine.py
===================
Turns the pipeline's target portfolio into broker orders via Interactive Brokers.

Design goals
------------
1. SAFE BY DEFAULT, with a deliberate paper→live progression.
       Defaults (dry_run=True): connect read-only, print the order plan, place
       nothing — anywhere.
       PAPER trade (the testing step): set
           params.dry_run     = False
           params.allow_orders = True
       with ib_config.paper_trading = True (default) → orders go to the IB
       PAPER account (port 7497). Real-money is impossible here.
       GO LIVE (real money): in addition to the two flags above, set
           ib_config.paper_trading = False   # live port 7496
           params.allow_live_money  = True    # explicit real-money gate
       So paper trading needs two opt-ins; trading real money needs four.

2. DETERMINISTIC CORE. All sizing / delta / guard logic is pure functions of
   (target_weights, nav, prices, current_positions) — fully unit-testable
   without a broker. The IB connection is a thin I/O shell around it.

3. NEVER CHANGES STRATEGY RETURNS. This module only reads pipeline output and
   places orders; it does not touch any strategy or backtest computation.

Pipeline flow
-------------
    cache = pickle.load("pipeline_cache.pkl")
    weights = build_target_weights(cache, params)        # {ticker: signed weight}
    engine  = ExecutionEngine(ib_config, params)
    plan    = engine.plan(weights)                        # reconcile vs broker
    engine.execute(plan)                                  # dry-run prints; live sends

Target construction (build_target_weights)
------------------------------------------
Combines the directional single-name signals the pipeline already produces
(momentum cross-section, expanded-MR, volatility, carry, calendar) weighted by
the orchestrator's per-strategy capital allocation. Each active strategy splits
its allocated capital equally across its non-zero positions, signed by
direction; contributions are summed per ticker, then capped per-name and scaled
to the gross-exposure limit. Pair/spread strategies (MR, pairs, stat-arb) are
intentionally NOT auto-executed here — their two-leg, hedge-ratio positions are
not represented as single-name weights and would need explicit leg handling.
"""

from __future__ import annotations

import os
import math
import json
import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

# ib_insync is optional at import time — only needed to actually connect.
try:
    from ib_insync import IB, Stock, MarketOrder, LimitOrder, util  # noqa: F401
    _IB = True
except ImportError:
    _IB = False


# ============================================================
#  PARAMETERS
# ============================================================

@dataclass
class ExecutionParams:
    # --- Safety switches (all three required to trade live money) ---
    dry_run:        bool = True    # True = print plan, place nothing (anywhere)
    allow_orders:   bool = False   # arm to SEND orders (to paper by default)
    allow_live_money: bool = False # extra gate: required to trade the LIVE
                                   #   (real-money) account, ignored on paper
    kill_switch_file: str = "HALT_TRADING"  # if this file exists, abort immediately

    # --- Order mechanics ---
    order_type:   str   = "MKT"    # "MKT" or "LMT"
    limit_offset_bps: float = 5.0  # marketable-limit offset for LMT orders

    # --- Position limits (fractions of net liquidation value) ---
    max_gross_exposure:  float = 1.00   # sum of |weights| ceiling (1.0 = no leverage)
    max_position_weight: float = 0.20   # per-name ceiling

    # --- Churn / fat-finger guards ---
    rebalance_threshold:  float = 0.005   # skip trades smaller than 0.5% of NAV
    min_order_notional:   float = 100.0   # skip dust orders
    max_order_notional:   float = 25_000  # reject any single order above this

    # --- Risk exits (sell conditions on LIVE positions) ---
    # Evaluated against the broker's average cost each run, BEFORE the plan
    # is built. A violating position's target is forced to 0 — the exit
    # overrides whatever the strategy signal wants. Works on shorts too
    # (P&L is measured in the position's direction).
    risk_exits_enabled: bool  = True
    stop_loss_pct:      float = 0.08     # close if position down ≥ 8% from avg cost
    take_profit_pct:    float = 0.20     # close if position up ≥ 20% (0 disables)
    # Trailing stop — protects PAPER gains from round-tripping. Arms only
    # once the position has been up ≥ trailing_arm_pct from cost (so a fresh
    # position is governed by the plain stop-loss, not the trail), then exits
    # if price gives back trailing_stop_pct from its high-water mark.
    # Example (defaults): up 15% then fading → exits near +8%, locking gains.
    trailing_stop_pct:  float = 0.06     # give-back from high-water mark (0 disables)
    trailing_arm_pct:   float = 0.05     # min favorable move before the trail arms

    # --- Portfolio de-risking (carry cash when conditions are hostile) ---
    # Two independent brakes, combined by taking the MOST conservative scale:
    #  • regime brake  — the pipeline's detected regime maps to a gross-
    #    exposure multiplier (e.g. high_vol → half size, unknown → half).
    #  • drawdown brake — live NAV down ≥ derisk_drawdown_pct from its
    #    tracked peak → scale to derisk_drawdown_scale (0 = full cash),
    #    flatten, and LATCH by creating the HALT_TRADING kill-switch file.
    #    Deleting the file re-arms (the peak resets to fire-time NAV).
    # Cash is a productive position: idle cash earns the risk-free rate in
    # backtests and real interest at IB, so "nothing is safe" → hold cash.
    derisk_enabled:       bool  = True
    derisk_regimes:       dict  = field(default_factory=lambda: {
        "high_vol": 0.5, "unknown": 0.5})
    derisk_drawdown_pct:  float = 0.10
    derisk_drawdown_scale: float = 0.0
    state_path:           str   = os.path.join(".nightly", "execution_state.json")

    # --- Capital tiers (allocation adapts to LIVE account size) ---
    # Small accounts: fewer/larger positions (per-name cap up), less churn
    # (rebalance threshold up), commission-aware order floors. Applied to
    # live NAV BEFORE targets are built, so the same config trades a $5K
    # account and a $500K account appropriately. Each entry:
    #   [nav_ceiling_or_None, {param overrides}] — first ceiling above NAV wins.
    capital_tiers_enabled: bool = False
    capital_tiers:         list = field(default_factory=list)

    # --- Risk profile (posture stamp) ---
    # Which config.RISK_PROFILES posture produced these params (set by
    # apply_risk_profile in main()). Informational: printed in the plan,
    # logged in execution_log.jsonl and pending_orders.json so the approvals
    # table always shows which posture proposed the trades.
    risk_profile: str = "conservative"

    # --- Instrument policy ---
    # long_only: drop short targets entirely (single names with sell signals
    # are simply not held; pair/spread strategies are skipped wholesale since
    # a pair needs its short leg). Closing an EXISTING short (buy-to-cover)
    # is always allowed — reducing risk is never blocked.
    # never_trade: execution-level blacklist. Research/signals still see
    # these tickers; the live book just never touches them.
    long_only:    bool  = False
    never_trade:  tuple = ()

    # --- Human approval gate (the last line of defence) ---
    # When on, proposed orders transmit only if ticked in the dashboard
    # (Live Broker → Trade Approvals) since the last send. approval_scope:
    #   "increases" — only orders that OPEN or INCREASE a position wait.
    #   "all"       — every strategy-driven order waits (entries, signal
    #                 exits, rebalance trims): tick nothing = trade nothing.
    # SAFETY CARVE-OUT in both scopes: exits fired by the risk overlay
    # (stop-loss / take-profit / trailing), drawdown-brake flattens and the
    # manual --flatten command NEVER wait — protection must not depend on a
    # human being present. Approvals are single-use and expire after 36h.
    require_approval:     bool = False
    approval_scope:       str  = "increases"
    pending_orders_path:  str  = os.path.join(".nightly", "pending_orders.json")
    approved_trades_path: str  = os.path.join(".nightly", "approved_trades.json")

    # --- Fallbacks for offline dry-run (no broker connection) ---
    default_nav:    float = 100_000.0
    log_path:       str   = "execution_log.jsonl"
    # --- Trade journal / account history (appended on live runs) ---
    journal_path:         str = os.path.join("reports", "trades_journal.jsonl")
    account_history_path: str = os.path.join("reports", "account_history.jsonl")

    # --- Per-strategy capital split inside build_target_weights ---
    # "equal"  : split a strategy's allocation equally across its open names
    # "per_trade": give each open name a fixed fraction (capital_per_trade)
    intra_strategy_split: str = "equal"
    capital_per_trade:    float = 0.10


# ============================================================
#  ORDER MODEL
# ============================================================

@dataclass
class Order:
    ticker:       str
    action:       str      # "BUY" / "SELL"
    quantity:     int      # shares (always positive)
    est_price:    float
    est_notional: float
    target_shares: int
    current_shares: int
    reason:       str = ""


@dataclass
class OrderPlan:
    nav:           float
    orders:        list                       = field(default_factory=list)
    skipped:       list                       = field(default_factory=list)
    target_shares: dict                       = field(default_factory=dict)
    current_shares: dict                      = field(default_factory=dict)
    risk_exits:    list                       = field(default_factory=list)
    risk_notes:    list                       = field(default_factory=list)
    flatten:       bool                       = False   # manual --flatten run
    timestamp:     str = ""

    @property
    def gross_notional(self) -> float:
        return sum(o.est_notional for o in self.orders)


# ============================================================
#  TARGET PORTFOLIO CONSTRUCTION  (pure)
# ============================================================

# Maps a cache key holding a per-ticker directional summary → (ticker_col, signal_col)
_DIRECTIONAL_SOURCES = {
    "momentum":        ("mom_cs",           "ticker", "cs_signal"),
    "expanded_mr":     ("expanded_summary", "Ticker", "Position"),
    "volatility":      ("vol_signals",      "Ticker", "Signal"),
    "carry":           ("carry_summary",    "Ticker", "Signal"),
    "calendar_spread": ("cal_summary",      "Ticker", "Signal"),
}


def _strategy_allocations(cache: dict) -> dict:
    """Pull {strategy_name: allocated_pct} for ACTIVE strategies from orch output."""
    orch = cache.get("orch_result") or {}
    table = orch.get("allocation_table")
    allocs = {}
    if isinstance(table, pd.DataFrame) and not table.empty:
        for _, row in table.iterrows():
            active = str(row.get("Active", "")).strip() in ("✅", "True", "true", "1")
            pct = float(row.get("Allocation_%", 0.0)) / 100.0
            if active and pct > 0:
                allocs[str(row["Strategy"])] = pct
    return allocs


def build_target_weights(cache: dict, params: Optional[ExecutionParams] = None,
                         explain: bool = False):
    """
    Build {ticker: signed target weight} from pipeline cache.

    Pure function of the cache. See module docstring for the aggregation rule.
    With explain=True returns (weights, contributions) where contributions is
    {ticker: {strategy: weight_contribution}} — used by the approval table.
    """
    p = params or ExecutionParams()
    allocs = _strategy_allocations(cache)
    raw: dict = {}
    contrib: dict = {}

    for strat, alloc_pct in allocs.items():
        src = _DIRECTIONAL_SOURCES.get(strat)
        if src is None:
            continue   # spread/pair strategies are not auto-executed (see docstring)
        cache_key, tcol, scol = src
        df = cache.get(cache_key)
        if not isinstance(df, pd.DataFrame) or df.empty or tcol not in df or scol not in df:
            continue

        # Non-zero directional positions for this strategy, filtered by the
        # instrument policy (long_only drops sell-signals at the source so
        # the strategy's allocation re-splits across its surviving longs).
        never = set(p.never_trade or ())
        positions = [(str(r[tcol]), float(r[scol])) for _, r in df.iterrows()
                     if float(r[scol]) != 0.0
                     and str(r[tcol]) not in never
                     and (not p.long_only or float(r[scol]) > 0)]
        if not positions:
            continue

        if p.intra_strategy_split == "per_trade":
            per_name = p.capital_per_trade
        else:  # equal split of the strategy's allocation across its open names
            per_name = alloc_pct / len(positions)

        for ticker, direction in positions:
            sign = 1.0 if direction > 0 else -1.0
            raw[ticker] = raw.get(ticker, 0.0) + sign * per_name
            contrib.setdefault(ticker, {})[strat] = sign * per_name

    # ── Spread / pair strategies: two-leg dollar exposures ───────────────
    # main.py caches a leg snapshot per pair strategy (chosen pair, hedge
    # ratio, current direction, latest leg prices). A long-spread position
    # (Y - beta*X) is long $Y and short $beta*X; we split the strategy's
    # allocation across the two legs by their dollar hedge ratio so the pair's
    # gross exposure equals its allocation.
    if not p.long_only:            # a pair REQUIRES its short leg — long-only
        never = set(p.never_trade or ())     # policy skips pairs wholesale
        for strat, snap in (cache.get("leg_snapshots") or {}).items():
            alloc_pct = allocs.get(strat)
            if alloc_pct is None or not snap:
                continue
            legs = _pair_leg_weights(snap, alloc_pct)
            if never and (set(legs) & never):
                continue                     # blacklisted leg → skip the pair
            for ticker, w in legs.items():
                raw[ticker] = raw.get(ticker, 0.0) + w
                contrib.setdefault(ticker, {})[strat] = w

    capped = _apply_portfolio_caps(raw, p)
    return (capped, contrib) if explain else capped


def _pair_leg_weights(snap: dict, alloc_pct: float) -> dict:
    """Signed per-leg weights for one pair position. {} if unusable."""
    try:
        Y, X   = snap["asset_y"], snap["asset_x"]
        beta   = float(snap["beta"]); pos = float(snap["position"])
        py, px = float(snap["price_y"]), float(snap["price_x"])
    except (KeyError, TypeError, ValueError):
        return {}
    gross = py + abs(beta) * px
    if gross <= 0 or pos == 0:
        return {}
    sign = 1.0 if pos > 0 else -1.0
    return {
        Y:  sign * alloc_pct * (py / gross),
        X: -sign * alloc_pct * (beta * px / gross),
    }


def _apply_portfolio_caps(weights: dict, p: ExecutionParams) -> dict:
    """Clip per-name, then scale the whole book down to the gross-exposure cap."""
    capped = {t: max(-p.max_position_weight, min(p.max_position_weight, w))
              for t, w in weights.items() if w != 0.0}
    gross = sum(abs(w) for w in capped.values())
    if gross > p.max_gross_exposure and gross > 0:
        scale = p.max_gross_exposure / gross
        capped = {t: w * scale for t, w in capped.items()}
    return capped


# ============================================================
#  ORDER COMPUTATION  (pure)
# ============================================================

def compute_target_shares(weights: dict, nav: float, prices: dict) -> dict:
    """{ticker: signed target share count} from weights, NAV and last prices."""
    out = {}
    for t, w in weights.items():
        px = prices.get(t)
        if px is None or px <= 0 or math.isnan(px):
            continue
        out[t] = int((w * nav) / px)   # truncate toward zero — never over-size
    return out


def apply_sell_conditions(target_shares: dict, current: dict, avg_costs: dict,
                          prices: dict, params: ExecutionParams,
                          marks: Optional[dict] = None):
    """
    Risk-exit overlay — the SELL conditions evaluated on live positions.

    Three rules per held position, first breach wins; a hit forces the
    target to 0 regardless of that day's strategy signals (reconciliation
    then emits the closing SELL / BUY-to-cover):

      stop-loss     : directional P&L vs avg cost ≤ −stop_loss_pct
      take-profit   : directional P&L vs avg cost ≥ +take_profit_pct
      trailing stop : once the position has been up ≥ trailing_arm_pct, exit
                      when price gives back trailing_stop_pct from its most
                      favorable price since entry (high-water mark for longs,
                      low-water for shorts).

    `marks` is the persisted {ticker: favorable-extreme price} dict; it is
    updated with today's prices and pruned to open positions. Pure function
    of its inputs → unit-testable without a broker.
    Returns (adjusted_target_shares, exits, updated_marks).
    """
    marks = dict(marks or {})
    if not params.risk_exits_enabled:
        return dict(target_shares), [], marks

    out, exits = dict(target_shares), []
    for sym, qty in current.items():
        if not qty:
            marks.pop(sym, None)
            continue
        px, cost = prices.get(sym), avg_costs.get(sym)
        if not px or not cost or px != px or cost != cost:   # missing/NaN
            continue
        direction = 1 if qty > 0 else -1

        # Update the favorable-extreme mark (seeded at cost on first sight)
        prev = marks.get(sym, cost)
        mark = max(prev, px) if direction > 0 else min(prev, px)
        marks[sym] = mark

        pnl = (px - cost) / abs(cost) * direction
        if pnl <= -abs(params.stop_loss_pct):
            out[sym] = 0
            exits.append({"ticker": sym, "reason": f"stop-loss {pnl:+.1%}",
                          "pnl_pct": round(pnl * 100, 2)})
            continue
        if params.take_profit_pct and pnl >= abs(params.take_profit_pct):
            out[sym] = 0
            exits.append({"ticker": sym, "reason": f"take-profit {pnl:+.1%}",
                          "pnl_pct": round(pnl * 100, 2)})
            continue
        if params.trailing_stop_pct:
            peak_gain = (mark - cost) / abs(cost) * direction
            armed     = peak_gain >= abs(params.trailing_arm_pct)
            gave_back = ((mark - px) if direction > 0 else (px - mark)) / abs(mark)
            if armed and gave_back >= abs(params.trailing_stop_pct):
                out[sym] = 0
                exits.append({"ticker": sym,
                              "reason": (f"trailing-stop {pnl:+.1%} "
                                         f"(peak {peak_gain:+.1%})"),
                              "pnl_pct": round(pnl * 100, 2)})

    # Marks only live as long as the position does
    marks = {s: m for s, m in marks.items() if current.get(s)}
    return out, exits, marks


APPROVAL_TTL_HOURS = 36    # approvals are single-use and go stale after this


def order_needs_approval(order: Order) -> bool:
    """True when the order OPENS or INCREASES absolute exposure."""
    return abs(order.target_shares) > abs(order.current_shares)


def classify_order(order: Order, risk_reasons: Optional[dict] = None,
                   derisk: str = "", flatten: bool = False):
    """
    Label an order for the approval table → (category, protective).

    PROTECTIVE (auto-execute; user may veto a specific one in the app):
      "stop-loss exit" / "take-profit exit" / "trailing-stop exit"
      (from the risk overlay), "drawdown brake" / "de-risk reduction"
      (reducing orders while the drawdown brake or regime brake is active —
      protection must not wait for a human), "manual flatten" (--flatten IS
      the human's command).
    NON-PROTECTIVE (transmit only when ticked):
      "strategy entry" (0 → position), "position increase",
      "signal exit" (position → 0 on signal), "rebalance trim".

    `derisk`: "" (calm) | "regime" (regime brake scaling) | "brake"
    (drawdown brake firing).
    """
    risk_reasons = risk_reasons or {}
    reducing = not order_needs_approval(order)
    if flatten:
        return "manual flatten", True
    if reducing and order.ticker in risk_reasons:
        reason = str(risk_reasons[order.ticker])
        for tag in ("stop-loss", "take-profit", "trailing-stop"):
            if reason.startswith(tag):
                return f"{tag} exit", True
        return "protective exit", True
    if reducing and derisk == "brake":
        return "drawdown brake", True
    if reducing and derisk == "regime":
        return "de-risk reduction", True
    if order.current_shares == 0:
        return "strategy entry", False
    if not reducing:
        return "position increase", False
    if order.target_shares == 0:
        return "signal exit", False
    return "rebalance trim", False


def load_decisions(path: str) -> dict:
    """Return {(ticker, action): allow_bool} from the app's saved decisions,
    or {} if the file is missing/stale (> APPROVAL_TTL_HOURS old). Supports
    the legacy 'approved' list (treated as allow=True)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        ts = datetime.datetime.fromisoformat(data.get("timestamp", ""))
        age_h = (datetime.datetime.now() - ts).total_seconds() / 3600
        if age_h > APPROVAL_TTL_HOURS:
            return {}
        out = {}
        for a in data.get("decisions", []):
            out[(str(a["ticker"]), str(a["action"]))] = bool(a.get("allow", False))
        for a in data.get("approved", []):          # legacy format
            out[(str(a["ticker"]), str(a["action"]))] = True
        return out
    except Exception:
        return {}


def apply_capital_tier(params: ExecutionParams, nav):
    """
    Adapt allocation parameters to the live account size. Returns
    (tiered_params, tier_label); the input params are never mutated.

    Rationale: percent-of-NAV sizing already scales positions, but the
    ECONOMICS don't scale linearly — IB's ~$1 minimum commission and
    whole-share rounding make many small positions expensive and imprecise
    on a small account. Tiers trade diversification for viable order sizes
    at the bottom, and tighten churn control as capital grows.

    Pure function of (params, nav) → unit-testable. No NAV (offline) or
    disabled tiers → params returned unchanged with label "default".
    """
    import dataclasses
    if not params.capital_tiers_enabled or not nav or not params.capital_tiers:
        return params, "default"
    for ceiling, overrides in params.capital_tiers:
        if ceiling is None or nav < float(ceiling):
            valid = {k: v for k, v in dict(overrides).items()
                     if hasattr(params, k)}
            label = (f"< ${float(ceiling):,.0f}" if ceiling is not None
                     else "unbounded")
            return dataclasses.replace(params, **valid), label
    return params, "default"


def apply_risk_profile(params: ExecutionParams, profile: str, profiles: dict):
    """
    Overlay the active risk profile's EXECUTION overrides onto params and
    stamp the profile name. Returns (new_params, applied_overrides); the
    input params are never mutated. "conservative" (and any unknown name)
    applies nothing — behaviour stays byte-identical to the base config.

    Ordering: main() applies the profile BEFORE apply_capital_tier, so on
    sub-$100K accounts the tier's sizing keys (per-name cap, churn, order
    clips) deliberately win over the profile's — those are commission and
    whole-share economics. The posture keys (take-profit, trailing stop,
    stop-loss, de-risk scales, drawdown brake) have no tier overlap and
    survive at every account size. The unbounded tier carries no overrides
    (see config.capital_tiers), so on the $1M account the profile applies
    in full.

    Pure function of its inputs → unit-testable.
    """
    import dataclasses
    if profile not in (profiles or {}):
        profile = "conservative"
    over  = dict((profiles or {}).get(profile, {}).get("execution", {}) or {})
    valid = {k: v for k, v in over.items() if hasattr(params, k)}
    valid["risk_profile"] = profile
    return dataclasses.replace(params, **valid), valid


def apply_risk_scaling(weights: dict, regime, nav: float, nav_peak: float,
                       params: ExecutionParams):
    """
    Portfolio de-risking overlay — scales GROSS exposure toward cash when
    conditions are hostile. Two independent brakes; the most conservative
    (smallest) scale wins:

      regime brake   : detected regime → multiplier from params.derisk_regimes
      drawdown brake : NAV down ≥ derisk_drawdown_pct from its tracked peak
                       → derisk_drawdown_scale (0.0 = full cash)

    Pure function of its inputs → unit-testable. Returns (scaled_weights,
    notes) where each note is {kind, reason, scale}. Scale 1.0 == no-op.
    """
    if not params.derisk_enabled or not weights:
        return dict(weights), []

    notes, scale = [], 1.0

    reg = str(getattr(regime, "value", regime) or "").lower()
    reg_scale = (params.derisk_regimes or {}).get(reg)
    if reg_scale is not None and reg_scale < 1.0:
        scale = min(scale, float(reg_scale))
        notes.append({"kind": "regime", "scale": float(reg_scale),
                      "reason": f"regime '{reg}' → gross ×{reg_scale:g}"})

    if nav_peak and nav and nav_peak > 0:
        dd = (nav_peak - nav) / nav_peak
        if dd >= abs(params.derisk_drawdown_pct):
            scale = min(scale, float(params.derisk_drawdown_scale))
            notes.append({"kind": "drawdown_brake",
                          "scale": float(params.derisk_drawdown_scale),
                          "reason": (f"NAV −{dd:.1%} from peak "
                                     f"${nav_peak:,.0f} → gross "
                                     f"×{params.derisk_drawdown_scale:g} "
                                     f"(latching kill-switch)")})

    if scale >= 1.0:
        return dict(weights), notes
    return {t: w * scale for t, w in weights.items()}, notes


def compute_orders(target_shares: dict, current_shares: dict,
                   prices: dict, nav: float, p: ExecutionParams) -> OrderPlan:
    """
    Diff target vs current holdings into a concrete, guard-checked order list.
    Pure — no broker calls.
    """
    plan = OrderPlan(nav=nav, target_shares=dict(target_shares),
                     current_shares=dict(current_shares),
                     timestamp=datetime.datetime.now().isoformat())

    universe = set(target_shares) | set(current_shares)
    for t in sorted(universe):
        tgt = int(target_shares.get(t, 0))
        cur = int(current_shares.get(t, 0))
        delta = tgt - cur
        px = prices.get(t)

        if delta == 0:
            continue
        if px is None or px <= 0 or math.isnan(px):
            plan.skipped.append({"ticker": t, "reason": "no price"})
            continue

        notional = abs(delta) * px

        # Churn guard: ignore tiny rebalances relative to NAV
        if notional < max(p.min_order_notional, p.rebalance_threshold * nav):
            plan.skipped.append({"ticker": t, "reason": f"below threshold (${notional:,.0f})"})
            continue

        # Fat-finger guard: never emit an oversized single order
        if notional > p.max_order_notional:
            # clip the order to the max notional rather than dropping it entirely
            clipped = int(p.max_order_notional / px) * (1 if delta > 0 else -1)
            if clipped == 0:
                plan.skipped.append({"ticker": t, "reason": "single share exceeds max notional"})
                continue
            plan.skipped.append({"ticker": t,
                                 "reason": f"clipped {delta:+d}→{clipped:+d} (max ${p.max_order_notional:,.0f})"})
            delta = clipped
            notional = abs(delta) * px

        plan.orders.append(Order(
            ticker=t, action=("BUY" if delta > 0 else "SELL"),
            quantity=abs(delta), est_price=float(px), est_notional=float(notional),
            target_shares=tgt, current_shares=cur,
            reason=f"{cur}→{tgt}",
        ))

    return plan


# ============================================================
#  EXECUTION ENGINE  (I/O shell)
# ============================================================

class ExecutionEngine:
    """
    Thin Interactive Brokers shell around the pure order logic.

    With defaults (dry_run=True) it connects read-only to read NAV/positions,
    builds the plan, prints it, and places nothing.
    """

    def __init__(self, ib_config, params: Optional[ExecutionParams] = None):
        self.cfg = ib_config
        self.p   = params or ExecutionParams()
        self.ib  = None
        self._avg_costs: dict = {}   # {sym: avg cost/share} — filled when connected

    # ---- safety ----------------------------------------------------------
    def _halted(self) -> bool:
        if os.path.exists(self.p.kill_switch_file):
            print(f"  [Execution] KILL SWITCH present ({self.p.kill_switch_file}) — aborting.")
            return True
        return False

    def _will_send(self) -> bool:
        """
        Whether orders will actually be transmitted.
        Paper: dry_run=False AND allow_orders=True.
        Live (real money): additionally requires paper_trading=False AND
        allow_live_money=True.
        """
        if self.p.dry_run or not self.p.allow_orders:
            return False
        if not self.cfg.paper_trading and not self.p.allow_live_money:
            return False   # live account but real-money gate not set
        return True

    def _account_label(self) -> str:
        return "PAPER" if self.cfg.paper_trading else "LIVE"

    # ---- connection ------------------------------------------------------
    def _connect(self, readonly: bool):
        if not _IB:
            raise RuntimeError("ib_insync not installed — pip install ib_insync")
        ib = IB()
        ib.connect(self.cfg.host, self.cfg.port, clientId=self.cfg.client_id + 10,
                   timeout=self.cfg.timeout, readonly=readonly)
        return ib

    def _usd_fx(self):
        """Base-currency units per 1 USD from the account ledger
        ($LEDGER-ExchangeRate, currency=USD), or None. 1.0 on USD-base
        accounts. Sanity-bounded so a bad row can never distort sizing."""
        try:
            for v in self.ib.accountValues():
                if v.tag.endswith("ExchangeRate") and v.currency == "USD":
                    fx = float(v.value)
                    if 0.2 < fx < 5.0:
                        return fx
        except Exception:
            pass
        return None

    def _nav_to_usd(self, nav_base: float, announce: bool = False):
        """Convert a base-currency NAV to USD for sizing. 2026-07-20 fix:
        NAV arrives in the account BASE currency (CAD) while every price and
        cap is USD — sizing shares as weight×NAV_CAD/price_USD oversized the
        whole book by the FX rate (~1.40×), turning the 100% gross cap into
        an effective ~140% and pushing the account onto USD margin
        (observed: USD cash −$723K against CAD cash +$1.00M)."""
        fx = self._usd_fx()
        if fx and abs(fx - 1.0) > 1e-6:
            self._fx_applied = True   # nav_peak currency guard reads this
            nav_usd = nav_base / fx
            if announce:
                print(f"  [Execution] NAV {nav_base:,.0f} (base ccy) → "
                      f"US${nav_usd:,.0f} @ fx {fx:.4f} — sizing in USD.")
            return nav_usd
        self._fx_applied = False
        return nav_base

    def prefetch_nav(self):
        """Connect (connection is kept open and reused by plan()) and return
        the live NAV in USD, or None when offline. Exists so capital-tier
        adaptation can run BEFORE the target book is built."""
        if not _IB:
            return None
        try:
            if self.ib is None or not self.ib.isConnected():
                self.ib = self._connect(readonly=not self._will_send())
        except Exception:
            return None
        try:
            for v in self.ib.accountSummary():
                if v.tag == "NetLiquidation":
                    return self._nav_to_usd(float(v.value))
        except Exception:
            pass
        return None

    def _account_state(self, prices_fallback: dict):
        """Return (nav, current_shares dict). Falls back to defaults when offline."""
        if self.p.dry_run and not _IB:
            return self.p.default_nav, {}
        try:
            if self.ib is None or not self.ib.isConnected():   # reuse prefetch conn
                self.ib = self._connect(readonly=not self._will_send())
        except Exception as e:
            print(f"  [Execution] Could not connect to IB ({e}); "
                  f"using offline fallback NAV=${self.p.default_nav:,.0f}, no positions.")
            return self.p.default_nav, {}

        nav = self.p.default_nav
        try:
            # accountSummary() returns NetLiquidation in the account's BASE
            # currency (e.g. CAD) — the old accountValues() USD filter found
            # no row on non-USD-base accounts and silently used default_nav.
            # 2026-07-20: base NAV is converted to USD before sizing (see
            # _nav_to_usd) — prices, caps and order clips are all USD, and
            # sizing off CAD NAV oversized every position by the FX rate.
            for v in self.ib.accountSummary():
                if v.tag == "NetLiquidation":
                    nav = self._nav_to_usd(float(v.value), announce=True)
                    break
        except Exception:
            pass

        current = {}
        try:
            for pos in self.ib.positions():
                sym = getattr(pos.contract, "symbol", None)
                if sym:
                    current[sym] = int(pos.position)
                    # avg cost per share — basis for the risk-exit overlay
                    try:
                        self._avg_costs[sym] = float(pos.avgCost)
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass
        return nav, current

    # ---- persisted engine state (NAV peak + position high-water marks) ----
    def _load_state(self) -> dict:
        try:
            with open(self.p.state_path, encoding="utf-8") as f:
                return dict(json.load(f))
        except Exception:
            return {}

    def _save_state(self, state: dict) -> None:
        try:
            os.makedirs(os.path.dirname(self.p.state_path) or ".", exist_ok=True)
            with open(self.p.state_path, "w", encoding="utf-8") as f:
                json.dump(state, f)
        except Exception:
            pass

    # ---- planning --------------------------------------------------------
    def plan(self, target_weights: dict, prices: Optional[dict] = None,
             regime=None) -> OrderPlan:
        """
        Build an OrderPlan. `prices` (last close per ticker) is required for
        offline dry-run; when connected live, IB last prices are fetched for
        any ticker missing from `prices`. `regime` (from the pipeline cache)
        feeds the de-risking overlay's regime brake.
        """
        prices = dict(prices or {})
        nav, current = self._account_state(prices)

        # ── Portfolio de-risking (regime + drawdown brakes → carry cash) ──
        # Peak NAV is tracked only on a live connection: the offline fallback
        # NAV would poison the peak. When the drawdown brake fires, the peak
        # resets to the fire-time NAV so deleting HALT_TRADING re-arms fresh.
        connected = self.ib is not None and self.ib.isConnected()
        state     = self._load_state() if connected else {}
        acct      = self._account_label()
        if state.get("account") not in (None, acct):
            # State from a DIFFERENT account must never carry over: a $1M
            # PAPER nav_peak on a $10K LIVE account would read as a −99%
            # drawdown and fire the brake on day one. Fresh start instead.
            print(f"  [Execution] Engine state belonged to "
                  f"{state.get('account')} — starting fresh for {acct}.")
            state = {}
        # 2026-07-20: nav_peak is currency-tagged. When the sizing basis
        # changed from base-CCY (CAD) to USD, the untagged CAD-era peak read
        # as a phantom −30% drawdown against the USD NAV and fired the
        # brake. A peak in a different unit than today's NAV is meaningless
        # — reset it rather than compare across currencies.
        nav_ccy = "USD" if getattr(self, "_fx_applied", False) else "BASE"
        if connected and state and state.get("nav_ccy") != nav_ccy:
            print(f"  [Execution] nav_peak was recorded in "
                  f"{state.get('nav_ccy') or 'untagged base'} units but NAV "
                  f"is now {nav_ccy} — resetting the peak to current NAV.")
            state.pop("nav_peak", None)
        nav_peak  = float(state.get("nav_peak", 0.0))
        marks     = dict(state.get("hwm", {}))
        if connected:
            nav_peak = max(nav_peak, nav)
        target_weights, risk_notes = apply_risk_scaling(
            target_weights, regime, nav if connected else 0.0, nav_peak, self.p)

        # Fill any missing prices from the broker if connected
        if self.ib is not None:
            for t in list(target_weights) + list(current):
                if t not in prices:
                    px = self._last_price(t)
                    if px is not None:
                        prices[t] = px

        target_shares = compute_target_shares(target_weights, nav, prices)

        # Risk-exit overlay: stop-loss / take-profit / trailing stop on live
        # positions wins over strategy targets (avg costs come from the
        # broker connection; offline dry-runs have none → no-op there).
        target_shares, risk_exits, marks = apply_sell_conditions(
            target_shares, current, getattr(self, "_avg_costs", {}) or {},
            prices, self.p, marks)

        # Persist engine state: NAV peak (reset when the drawdown brake
        # fires, so deleting HALT_TRADING re-arms fresh) + high-water marks.
        if connected:
            fired = any(n["kind"] == "drawdown_brake" for n in risk_notes)
            self._save_state({"nav_peak": float(nav if fired else nav_peak),
                              "nav_ccy": nav_ccy,
                              "hwm": marks, "account": acct})

        plan = compute_orders(target_shares, current, prices, nav, self.p)
        plan.risk_exits = risk_exits
        plan.risk_notes = risk_notes
        return plan

    def _last_price(self, ticker: str) -> Optional[float]:
        try:
            contract = Stock(ticker, "SMART", "USD")
            self.ib.qualifyContracts(contract)
            t = self.ib.reqMktData(contract, "", snapshot=True)
            self.ib.sleep(1.0)
            px = t.last if t.last == t.last else (t.close if t.close == t.close else None)
            return float(px) if px else None
        except Exception:
            return None

    # ---- execution -------------------------------------------------------
    def execute(self, plan: OrderPlan) -> dict:
        """
        Print the plan; transmit orders only if armed (paper or live) and not
        halted. Always writes the plan to the execution log.
        """
        # ── Human approval gate (filtered BEFORE printing so the plan shows
        # exactly what will happen):
        #   protective orders → transmit automatically unless explicitly
        #     VETOED (unticked + saved) in the app;
        #   strategy orders   → transmit only when ticked ("all" scope) or,
        #     in "increases" scope, only entries/increases wait.
        if self._will_send() and self.p.require_approval:
            decisions = load_decisions(self.p.approved_trades_path)
            derisk = ("brake" if any(n["kind"] == "drawdown_brake"
                                     for n in plan.risk_notes)
                      else ("regime" if plan.risk_notes else ""))
            rr    = {x["ticker"]: x["reason"] for x in plan.risk_exits}
            kept  = []
            for o in plan.orders:
                cat, protective = classify_order(o, rr, derisk, plan.flatten)
                d = decisions.get((o.ticker, o.action))
                if protective:
                    if d is False:
                        plan.skipped.append({
                            "ticker": o.ticker,
                            "reason": f"{cat} VETOED in the app — position left as-is"})
                        continue
                    kept.append(o)          # auto — protection runs itself
                    continue
                gated = (self.p.approval_scope == "all"
                         or order_needs_approval(o))
                if gated and d is not True:
                    plan.skipped.append({
                        "ticker": o.ticker,
                        "reason": (f"{cat}: awaiting approval — tick it in "
                                   "the app (Live Broker → Trade Approvals)")})
                    continue
                kept.append(o)
            plan.orders = kept

        self._print_plan(plan)
        self._log(plan)

        if self._halted():
            self._snapshot_account("halted")
            return {"placed": 0, "mode": "halted"}

        if not self._will_send():
            if self.p.dry_run:
                mode = "dry_run"
            elif not self.p.allow_orders:
                mode = "not_armed"
            else:
                mode = "live_money_gate"   # live account, allow_live_money missing
            hint = ("set allow_orders=True (and dry_run=False) to send to PAPER"
                    if mode != "live_money_gate"
                    else "set allow_live_money=True to trade the LIVE account")
            print(f"  [Execution] No orders sent (mode={mode}) — {hint}.")
            self._snapshot_account(mode)
            return {"placed": 0, "mode": mode}

        # Sending path (paper or live, per ib_config)
        if self.ib is None or not self.ib.isConnected():
            print(f"  [Execution] Not connected — cannot place {self._account_label()} orders.")
            return {"placed": 0, "mode": "disconnected"}
        print(f"  [Execution] Transmitting {len(plan.orders)} orders to "
              f"{self._account_label()} account (port {self.cfg.port})...")

        placed = 0
        for o in plan.orders:
            try:
                contract = Stock(o.ticker, "SMART", "USD")
                self.ib.qualifyContracts(contract)
                if self.p.order_type == "LMT":
                    off = o.est_price * (self.p.limit_offset_bps / 1e4)
                    lmt = o.est_price + off if o.action == "BUY" else o.est_price - off
                    order = LimitOrder(o.action, o.quantity, round(lmt, 2))
                else:
                    order = MarketOrder(o.action, o.quantity)
                self.ib.placeOrder(contract, order)
                placed += 1
                print(f"  [Execution] SENT {o.action} {o.quantity} {o.ticker} @ ~{o.est_price:.2f}")
            except Exception as e:
                print(f"  [Execution] FAILED {o.action} {o.quantity} {o.ticker}: {e}")

        # ── Trade journal: give fills a few seconds, then record them ────
        if placed:
            try:
                self.ib.sleep(5.0)
                self._journal_fills()
            except Exception as e:
                print(f"  [Execution] Journal write failed: {e}")
            # Approvals are single-use: consume after a transmitting run so
            # yesterday's ticks can never authorise tomorrow's trades.
            if self.p.require_approval:
                try:
                    os.remove(self.p.approved_trades_path)
                    print("  [Execution] Approvals consumed (single-use).")
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
        self._snapshot_account("post_send")
        return {"placed": placed, "mode": self._account_label().lower()}

    # ---- journal / account history ----------------------------------------
    def _journal_fills(self) -> None:
        """Append this session's fills (with commission + realized P&L when
        IB reports them) to the trade journal. The engine connects fresh per
        run, so ib.fills() contains only this run's executions."""
        fills = self.ib.fills()
        if not fills:
            print("  [Execution] No fills reported yet (orders may still be "
                  "working) — journal will catch them via account history.")
            return
        os.makedirs(os.path.dirname(self.p.journal_path) or ".", exist_ok=True)
        with open(self.p.journal_path, "a", encoding="utf-8") as f:
            for fl in fills:
                ex, cr = fl.execution, fl.commissionReport
                rec = {
                    "timestamp":    str(fl.time),
                    "ticker":       getattr(fl.contract, "symbol", "?"),
                    "side":         "BUY" if ex.side == "BOT" else "SELL",
                    "shares":       float(ex.shares),
                    "price":        float(ex.price),
                    "commission":   getattr(cr, "commission", None),
                    "realized_pnl": getattr(cr, "realizedPNL", None),
                    "exec_id":      ex.execId,
                    "account":      self._account_label(),
                }
                f.write(json.dumps(rec, default=str) + "\n")
        print(f"  [Execution] Journaled {len(fills)} fill(s) → {self.p.journal_path}")

    def _snapshot_account(self, mode: str) -> None:
        """Append NAV/cash/P&L + open positions to the account history file
        (one line per connected run — the dashboard charts this)."""
        if self.ib is None or not self.ib.isConnected():
            return
        try:
            tags = {}
            for v in self.ib.accountSummary():
                if v.tag in ("NetLiquidation", "TotalCashValue",
                             "UnrealizedPnL", "RealizedPnL",
                             "GrossPositionValue"):
                    try:
                        tags[v.tag] = float(v.value)
                    except ValueError:
                        pass
            positions = [{"ticker": getattr(p_.contract, "symbol", "?"),
                          "qty": int(p_.position),
                          "avg_cost": round(float(p_.avgCost), 4)}
                         for p_ in self.ib.positions()]
            # nav/cash stay in BASE currency for continuity with the existing
            # history series; nav_usd/fx_usd added 2026-07-20 so USD-consistent
            # views don't have to re-derive the rate.
            fx = self._usd_fx()
            nav_base = tags.get("NetLiquidation")
            rec = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                   "mode": mode, "account": self._account_label(),
                   "nav": nav_base,
                   "cash": tags.get("TotalCashValue"),
                   "gross": tags.get("GrossPositionValue"),
                   "unrealized_pnl": tags.get("UnrealizedPnL"),
                   "realized_pnl": tags.get("RealizedPnL"),
                   "fx_usd": fx,
                   "nav_usd": (round(nav_base / fx, 2)
                               if nav_base and fx else None),
                   "positions": positions}
            os.makedirs(os.path.dirname(self.p.account_history_path) or ".",
                        exist_ok=True)
            with open(self.p.account_history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception as e:
            print(f"  [Execution] Account snapshot failed: {e}")

    def disconnect(self):
        try:
            if self.ib is not None and self.ib.isConnected():
                self.ib.disconnect()
        except Exception:
            pass

    # ---- reporting -------------------------------------------------------
    def _print_plan(self, plan: OrderPlan):
        print(f"\n  ── Order plan ── NAV=${plan.nav:,.0f} | "
              f"{len(plan.orders)} orders | gross=${plan.gross_notional:,.0f}")
        if not plan.orders:
            print("    (no orders — book already at target)")
        for n in plan.risk_notes:
            print(f"    ⚠ DE-RISK — {n['reason']}")
        for x in plan.risk_exits:
            print(f"    ⚠ RISK EXIT {x['ticker']:<6s} — {x['reason']} "
                  f"(overrides strategy target)")
        for o in plan.orders:
            print(f"    {o.action:4s} {o.quantity:>6d} {o.ticker:<6s} "
                  f"@ ~{o.est_price:>8.2f}  ${o.est_notional:>10,.0f}   [{o.reason}]")
        for s in plan.skipped:
            print(f"    skip {s['ticker']:<6s} — {s['reason']}")

    def _log(self, plan: OrderPlan):
        try:
            rec = {"timestamp": plan.timestamp, "nav": plan.nav,
                   "mode": (self._account_label().lower() if self._will_send() else "dry_run"),
                   "risk_profile": getattr(self.p, "risk_profile", "conservative"),
                   "orders": [asdict(o) for o in plan.orders],
                   "skipped": plan.skipped,
                   "risk_exits": plan.risk_exits,
                   "risk_notes": plan.risk_notes}
            with open(self.p.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            print(f"  [Execution] Could not write log: {e}")


# ============================================================
#  STANDALONE ENTRY POINT  (safe dry-run from the latest pipeline cache)
# ============================================================

# Per-strategy "justification" columns shown in the approval table.
_JUSTIFY_COLS = {
    "momentum":        ["momentum_score"],
    "expanded_mr":     ["Signal_Score", "OU_Z", "RSI"],
    "volatility":      ["RV_Med_%", "Vol_Regime"],
    "carry":           ["Carry_Est_%"],
    "calendar_spread": ["Latest_Z", "Half_Life"],
}


def _justify(cache: dict, ticker: str, strategies) -> str:
    """Compact 'why' string for the approval table, e.g.
    'momentum_score 0.83 · OU_Z -2.1'. Best-effort — missing data is skipped."""
    bits = []
    for strat in strategies:
        src = _DIRECTIONAL_SOURCES.get(strat)
        if not src:
            continue
        df = cache.get(src[0])
        if not isinstance(df, pd.DataFrame) or df.empty or src[1] not in df:
            continue
        row = df[df[src[1]].astype(str) == ticker]
        if row.empty:
            continue
        for col in _JUSTIFY_COLS.get(strat, []):
            if col in row.columns:
                val = row.iloc[0][col]
                try:
                    bits.append(f"{col} {float(val):.2f}")
                except (TypeError, ValueError):
                    bits.append(f"{col} {val}")
    return " · ".join(bits[:4]) or "—"


def write_pending_orders(plan: OrderPlan, cache: dict,
                         params: ExecutionParams, regime, weights: dict) -> None:
    """
    Persist EVERY order of this plan — categorised and flagged protective or
    not — for the dashboard's approval table. Protective rows execute
    automatically (veto-able in the app); strategy rows wait for a tick.
    Overwrites on every run so the app always shows the current proposals.
    """
    try:
        _, contrib = build_target_weights(cache, params, explain=True)
    except Exception:
        contrib = {}
    reg   = str(getattr(regime, "value", regime) or "unknown")
    derisk = ("brake" if any(n["kind"] == "drawdown_brake"
                             for n in plan.risk_notes)
              else ("regime" if plan.risk_notes else ""))
    rr    = {x["ticker"]: x["reason"] for x in plan.risk_exits}
    rows  = []
    for o in plan.orders:
        cat, protective = classify_order(o, rr, derisk, plan.flatten)
        strats = contrib.get(o.ticker, {})
        rows.append({
            "ticker":         o.ticker,
            "action":         o.action,
            "category":       cat,
            "protective":     protective,
            "quantity":       o.quantity,
            "est_price":      o.est_price,
            "est_notional":   round(o.est_notional, 2),
            "current_shares": o.current_shares,
            "target_shares":  o.target_shares,
            "weight_pct":     round(float(weights.get(o.ticker, 0.0)) * 100, 2),
            "strategies":     ", ".join(f"{s} ({w:+.0%})"
                                        for s, w in strats.items()) or "—",
            "why":            (rr.get(o.ticker)
                               or _justify(cache, o.ticker, strats.keys())),
        })
    rec = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
           "regime": reg, "nav": plan.nav,
           "risk_profile": getattr(params, "risk_profile", "conservative"),
           "require_approval": bool(params.require_approval),
           "approval_scope": params.approval_scope,
           "orders": rows}
    try:
        os.makedirs(os.path.dirname(params.pending_orders_path) or ".",
                    exist_ok=True)
        with open(params.pending_orders_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, default=str)
    except Exception as e:
        print(f"  [Execution] Could not write pending orders: {e}")


def _last_prices_from_cache(cache: dict) -> dict:
    px = cache.get("prices")
    if isinstance(px, pd.DataFrame) and not px.empty:
        return {str(t): float(v) for t, v in px.iloc[-1].items() if v == v}
    return {}


def _market_hours_ok(now_et: Optional[datetime.datetime] = None) -> bool:
    """
    True only Mon-Fri 09:30-15:55 US/Eastern. Guards the --send path: a MKT
    order transmitted after hours (late-fired task, manual evening run) would
    queue overnight and fill at the NEXT open at an unknown price — refuse
    instead. Does not know exchange holidays; on those days queued fills are
    the (paper-tolerable) worst case, or drop HALT_TRADING the night before.
    """
    if now_et is None:
        try:
            from zoneinfo import ZoneInfo
            now_et = datetime.datetime.now(ZoneInfo("America/New_York"))
        except Exception:
            now_et = datetime.datetime.now()   # fallback: machine local time
    if now_et.weekday() >= 5:
        return False
    return (9, 30) <= (now_et.hour, now_et.minute) < (15, 55)


def main():
    """
    `python execution_engine.py`        — DRY-RUN order plan from the latest
        pipeline cache; places nothing, regardless of config. The safe default.
    `python execution_engine.py --send` — load config.EXECUTION and, if it is
        armed (dry_run=False, allow_orders=True), TRANSMIT the plan. Paper vs
        live is decided by config.IB / allow_live_money per the safety ladder
        in the module docstring. Used by the scheduled paper-execution task.
    `python execution_engine.py --send --flatten` — GO TO CASH: target book is
        forced empty, so the reconciliation closes every open position (same
        gates, guards and market-hours window as a normal send). Use before a
        withdrawal or whenever you want out of everything.
    """
    import sys, pickle
    for s in ("stdout", "stderr"):
        try: getattr(sys, s).reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass

    from data_loader import IBConfig
    import config

    try:
        with open("pipeline_cache.pkl", "rb") as f:
            cache = pickle.load(f)
    except (FileNotFoundError, EOFError, pickle.UnpicklingError) as e:
        print(f"  Cannot read pipeline_cache.pkl ({type(e).__name__}) — "
              f"run the pipeline first (python main.py).")
        return 1

    if "--send" in sys.argv[1:]:
        params = ExecutionParams(**config.EXECUTION)
        print(f"  [Execution] --send: config.EXECUTION loaded "
              f"(dry_run={params.dry_run}, allow_orders={params.allow_orders}, "
              f"allow_live_money={params.allow_live_money})")
        if not _market_hours_ok():
            print("  [Execution] Outside market hours (Mon-Fri 09:30-15:55 ET) "
                  "— degrading to DRY-RUN so nothing queues for the next open.")
            params = ExecutionParams(dry_run=True)
    else:
        # Faithful preview: same policy/knobs as the armed run (long-only,
        # blacklist, caps, de-risking) with sending force-disabled — the bare
        # invocation still NEVER transmits, regardless of config.
        params = ExecutionParams(**{**config.EXECUTION,
                                    "dry_run": True, "allow_orders": False})

    # ── Risk profile: 🛡 conservative (base) or 🚀 growth (dashboard toggle).
    # Applied BEFORE capital tiers — see apply_risk_profile for why.
    profile = config.active_risk_profile()
    params, prof_over = apply_risk_profile(params, profile,
                                           getattr(config, "RISK_PROFILES", {}))
    prof_keys = sorted(k for k in prof_over if k != "risk_profile")
    print(f"  [Execution] Risk profile: {params.risk_profile.upper()}"
          + (f" — overrides: {', '.join(prof_keys)}" if prof_keys
             else " (base values)"))

    engine = ExecutionEngine(IBConfig(**config.IB), params)   # Gateway/paper per config.IB

    # ── Capital tiers: adapt allocation knobs to the LIVE account size ──
    # (before targets are built, so per-name caps use the tiered value).
    nav_live = engine.prefetch_nav()
    params, tier = apply_capital_tier(params, nav_live)
    engine.p = params
    if tier != "default":
        print(f"  [Execution] Capital tier {tier} (NAV ${nav_live:,.0f}): "
              f"per-name {params.max_position_weight:.0%}, "
              f"churn ≥{params.rebalance_threshold:.1%} NAV, "
              f"order clip ${params.max_order_notional:,.0f}")

    flatten_mode = "--flatten" in sys.argv[1:]
    if flatten_mode:
        weights = {}
        print("  [Execution] --flatten: target book EMPTY — closing every "
              "open position (going to cash).")
    else:
        weights = build_target_weights(cache, params)
        if not weights:
            print("  No directional target positions in cache "
                  "(no active single-name strategy signals).")
            return 0
        print("  Target book (signed weight of NAV):")
        for t, w in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
            print(f"    {t:<6s} {w:+.3f}")

    # Detected regime feeds the de-risking overlay's regime brake.
    regime = cache.get("current_regime")

    plan   = engine.plan(weights, prices=_last_prices_from_cache(cache),
                         regime=regime)
    plan.flatten = flatten_mode
    # Refresh the dashboard's approval table with this plan's proposals —
    # every order, categorised (protective rows auto-execute, veto-able).
    write_pending_orders(plan, cache, params, regime, weights)
    armed = engine._will_send()   # capture BEFORE disconnect
    engine.execute(plan)
    engine.disconnect()

    # Drawdown brake LATCH: after flattening, drop the kill-switch file so no
    # new positions open until a human deletes it (the NAV peak was reset at
    # fire time, so deleting the file re-arms the brake from the new level).
    # 2026-07-20: only an ARMED run may latch — a read-only dry-run preview
    # must never mutate live safety state (a preview once created
    # HALT_TRADING and would have silently blocked the next real session).
    if any(n["kind"] == "drawdown_brake" for n in plan.risk_notes) and not armed:
        print("  [Execution] Drawdown brake fired in PREVIEW — kill-switch "
              "NOT written (dry-run must not change live safety state).")
    if any(n["kind"] == "drawdown_brake" for n in plan.risk_notes) and armed:
        try:
            with open(params.kill_switch_file, "w", encoding="utf-8") as f:
                f.write("Created automatically by the drawdown brake "
                        f"({plan.timestamp}).\n"
                        "The book was scaled to cash. Delete this file to "
                        "resume trading (the NAV peak has been reset).\n")
            print(f"  [Execution] Drawdown brake LATCHED — {params.kill_switch_file} "
                  "created; delete it to resume trading.")
        except Exception as e:
            print(f"  [Execution] Could not write kill-switch file: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
