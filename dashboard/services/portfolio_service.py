"""Portfolio service - live Alpaca data + snapshot queries."""

from __future__ import annotations

import json
import logging
from typing import Any

from storage.database import Database

logger = logging.getLogger(__name__)


def get_live_account(settings) -> dict[str, Any]:
    """Fetch live account data from Alpaca."""
    try:
        from alpaca.trading.client import TradingClient

        client = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
            paper=True,
        )
        account = client.get_account()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "buying_power": float(account.buying_power),
            "portfolio_value": float(account.portfolio_value),
        }
    except Exception as exc:
        logger.warning("Failed to fetch live account: %s", exc)
        return {}


def get_live_positions(settings) -> dict[str, dict[str, Any]]:
    """Fetch live positions from Alpaca."""
    try:
        from alpaca.trading.client import TradingClient

        client = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
            paper=True,
        )
        positions = client.get_all_positions()
        result = {}
        for pos in positions:
            result[pos.symbol] = {
                "qty": float(pos.qty),
                "market_value": float(pos.market_value),
                "avg_entry_price": float(pos.avg_entry_price),
                "unrealized_pl": float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc),
                "current_price": float(pos.current_price),
            }
        return result
    except Exception as exc:
        logger.warning("Failed to fetch live positions: %s", exc)
        return {}


def get_portfolio_snapshots(db: Database, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent portfolio snapshots for the equity curve."""
    rows = db.fetchall(
        "SELECT * FROM portfolio_snapshots ORDER BY created_at ASC LIMIT ?",
        (limit,),
    )
    results = []
    for row in rows:
        results.append({
            "id": row["id"],
            "run_id": row["run_id"],
            "total_equity": row["total_equity"],
            "cash": row["cash"],
            "positions": json.loads(row["positions_json"]) if row["positions_json"] else {},
            "created_at": row["created_at"],
        })
    return results


def get_latest_snapshot(db: Database) -> dict[str, Any] | None:
    """Return the most recent portfolio snapshot."""
    row = db.fetchone(
        "SELECT * FROM portfolio_snapshots ORDER BY created_at DESC LIMIT 1"
    )
    if not row:
        return None
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "total_equity": row["total_equity"],
        "cash": row["cash"],
        "positions": json.loads(row["positions_json"]) if row["positions_json"] else {},
        "created_at": row["created_at"],
    }


def get_portfolio_summary(settings, db: Database) -> dict[str, Any]:
    """Combined summary: live account + latest snapshot + positions."""
    account = get_live_account(settings)
    positions = get_live_positions(settings)
    latest = get_latest_snapshot(db)
    snapshots = get_portfolio_snapshots(db)

    # Compute daily P&L from snapshots
    daily_pl = 0.0
    daily_pl_pct = 0.0
    if len(snapshots) >= 2:
        prev = snapshots[-2]["total_equity"]
        curr = snapshots[-1]["total_equity"]
        daily_pl = curr - prev
        if prev > 0:
            daily_pl_pct = daily_pl / prev

    total_unrealized_pl = sum(p.get("unrealized_pl", 0.0) for p in positions.values())

    return {
        "account": account,
        "positions": positions,
        "latest_snapshot": latest,
        "snapshots": snapshots,
        "daily_pl": daily_pl,
        "daily_pl_pct": daily_pl_pct,
        "total_unrealized_pl": total_unrealized_pl,
        "position_count": len(positions),
    }
