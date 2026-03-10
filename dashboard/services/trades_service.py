"""Trade history service - query trade_history table."""

from __future__ import annotations

from typing import Any

from storage.database import Database


def get_trades(
    db: Database,
    symbol: str | None = None,
    side: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Get trade history with optional filters."""
    conditions = []
    params: list = []

    if symbol:
        conditions.append("symbol = ?")
        params.append(symbol)
    if side:
        conditions.append("side = ?")
        params.append(side)

    where = ""
    if conditions:
        where = "WHERE " + " AND ".join(conditions)

    rows = db.fetchall(
        f"SELECT * FROM trade_history {where} ORDER BY created_at DESC LIMIT ?",
        tuple(params + [limit]),
    )
    return [_row_to_dict(r) for r in rows]


def get_trade_summary(db: Database) -> dict[str, Any]:
    """Get aggregate trade statistics."""
    total = db.fetchone("SELECT COUNT(*) as cnt FROM trade_history")
    buys = db.fetchone("SELECT COUNT(*) as cnt FROM trade_history WHERE side = 'buy'")
    sells = db.fetchone("SELECT COUNT(*) as cnt FROM trade_history WHERE side = 'sell'")
    filled = db.fetchone("SELECT COUNT(*) as cnt FROM trade_history WHERE status = 'filled' OR status = 'accepted'")

    return {
        "total_trades": total["cnt"] if total else 0,
        "total_buys": buys["cnt"] if buys else 0,
        "total_sells": sells["cnt"] if sells else 0,
        "total_filled": filled["cnt"] if filled else 0,
    }


def get_trade_frequency(db: Database, limit: int = 30) -> list[dict[str, Any]]:
    """Get trade count grouped by date for the frequency chart."""
    rows = db.fetchall(
        """SELECT DATE(created_at) as trade_date, COUNT(*) as count
           FROM trade_history
           GROUP BY DATE(created_at)
           ORDER BY trade_date DESC
           LIMIT ?""",
        (limit,),
    )
    return [{"date": r["trade_date"], "count": r["count"]} for r in rows]


def get_traded_symbols(db: Database) -> list[str]:
    """Return distinct symbols from trade history."""
    rows = db.fetchall(
        "SELECT DISTINCT symbol FROM trade_history ORDER BY symbol"
    )
    return [r["symbol"] for r in rows]


def _row_to_dict(row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "symbol": row["symbol"],
        "side": row["side"],
        "qty": row["qty"],
        "order_type": row["order_type"],
        "status": row["status"],
        "alpaca_order_id": row["alpaca_order_id"],
        "filled_price": row["filled_price"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
