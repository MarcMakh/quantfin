"""
live_broker.py
==============
Live, read-only account + position snapshot from Interactive Brokers
(Gateway or TWS) for the dashboard's Live Broker panel.

Defensive by design: every failure path returns {"connected": False, "error": ...}
so the dashboard never crashes when Gateway is down or ib_insync isn't installed.
One snapshot per call (connect → read → disconnect) — simplest and robust inside
Streamlit's threading model, and read-only so it can never place an order.
"""

import asyncio

try:
    from ib_insync import IB
    _IB = True
except ImportError:
    _IB = False


def _ensure_event_loop():
    """ib_insync needs an event loop in the current (Streamlit script) thread."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


def fetch_account_state(ib_config, timeout: float = 8.0) -> dict:
    """
    Returns a dict:
        {connected, account, port, nav, cash, gross,
         unrealized_pnl, realized_pnl, positions: [ {Symbol, Qty, Avg Cost,
         Price, Mkt Value, Unreal P&L}, ... ]}
    or {connected: False, error: ...} on any problem.
    """
    if not _IB:
        return {"connected": False,
                "error": "ib_insync not installed — run: py -3.13 -m pip install ib_insync"}

    _ensure_event_loop()
    ib = IB()
    try:
        ib.connect(ib_config.host, ib_config.port,
                   clientId=ib_config.client_id + 20,   # distinct: data(+0/+99), exec(+10)
                   timeout=timeout, readonly=True)
    except Exception as e:
        return {"connected": False, "error": str(e),
                "port": ib_config.port, "account": ib_config.mode_label}

    try:
        ib.sleep(1.0)   # let the initial account snapshot arrive
        tags = {}
        # accountSummary() is a blocking request that returns account-level
        # tags in the account's BASE currency — accountValues() filtered on
        # currency == "USD" silently dropped everything on non-USD-base
        # accounts (e.g. CAD), leaving NAV/cash blank in the panel.
        for v in ib.accountSummary():
            if v.tag in ("NetLiquidation", "TotalCashValue", "UnrealizedPnL",
                         "RealizedPnL", "GrossPositionValue"):
                try:
                    tags[v.tag] = float(v.value)
                except ValueError:
                    pass

        positions = []
        for it in ib.portfolio():
            positions.append({
                "Symbol":     getattr(it.contract, "symbol", "?"),
                "Qty":        int(it.position),
                "Avg Cost":   round(float(it.averageCost), 2),
                "Price":      round(float(it.marketPrice), 2),
                "Mkt Value":  round(float(it.marketValue), 2),
                "Unreal P&L": round(float(it.unrealizedPNL), 2),
            })

        # IB's accountSummary doesn't always publish UnrealizedPnL; fall back
        # to the sum of per-position P&L (which portfolio() always provides)
        # so the headline metric isn't blank.
        unrealized = tags.get("UnrealizedPnL")
        if unrealized is None and positions:
            unrealized = round(sum(p["Unreal P&L"] for p in positions), 2)

        return {
            "connected":      True,
            "account":        ib_config.mode_label,
            "port":           ib_config.port,
            "nav":            tags.get("NetLiquidation"),
            "cash":           tags.get("TotalCashValue"),
            "gross":          tags.get("GrossPositionValue"),
            "unrealized_pnl": unrealized,
            "realized_pnl":   tags.get("RealizedPnL"),
            "positions":      positions,
        }
    except Exception as e:
        return {"connected": False, "error": str(e), "account": ib_config.mode_label}
    finally:
        try:
            ib.disconnect()
        except Exception:
            pass
