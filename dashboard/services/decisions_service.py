"""Agent decisions service - query agent_decisions table."""

from __future__ import annotations

import json
from typing import Any

from storage.database import Database


def get_symbols_with_decisions(db: Database) -> list[str]:
    """Return distinct symbols that have agent decisions."""
    rows = db.fetchall(
        "SELECT DISTINCT symbol FROM agent_decisions ORDER BY symbol"
    )
    return [row["symbol"] for row in rows]


def get_latest_decisions_for_symbol(db: Database, symbol: str) -> list[dict[str, Any]]:
    """Get the most recent set of agent decisions for a symbol (latest run)."""
    # Find the latest run_id for this symbol
    row = db.fetchone(
        "SELECT run_id FROM agent_decisions WHERE symbol = ? ORDER BY created_at DESC LIMIT 1",
        (symbol,),
    )
    if not row:
        return []

    run_id = row["run_id"]
    rows = db.fetchall(
        "SELECT * FROM agent_decisions WHERE run_id = ? AND symbol = ? ORDER BY id",
        (run_id, symbol),
    )
    return [_row_to_dict(r) for r in rows]


def get_all_latest_decisions(db: Database) -> dict[str, list[dict[str, Any]]]:
    """Get the latest decisions for every symbol, grouped by symbol."""
    # Find the latest run_id
    row = db.fetchone(
        "SELECT run_id FROM agent_decisions ORDER BY created_at DESC LIMIT 1"
    )
    if not row:
        return {}

    run_id = row["run_id"]
    rows = db.fetchall(
        "SELECT * FROM agent_decisions WHERE run_id = ? ORDER BY symbol, id",
        (run_id,),
    )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        d = _row_to_dict(r)
        grouped.setdefault(d["symbol"], []).append(d)
    return grouped


def get_decision_history(db: Database, symbol: str, limit: int = 50) -> list[dict[str, Any]]:
    """Get historical decisions for a symbol across multiple runs."""
    rows = db.fetchall(
        """SELECT * FROM agent_decisions
           WHERE symbol = ?
           ORDER BY created_at DESC
           LIMIT ?""",
        (symbol, limit),
    )
    return [_row_to_dict(r) for r in rows]


def get_signal_heatmap(db: Database) -> list[dict[str, Any]]:
    """Get the latest signal for each (symbol, agent) pair for a heatmap."""
    # Use the latest run
    row = db.fetchone(
        "SELECT run_id FROM agent_decisions ORDER BY created_at DESC LIMIT 1"
    )
    if not row:
        return []

    run_id = row["run_id"]
    rows = db.fetchall(
        """SELECT symbol, agent_name, signal, confidence
           FROM agent_decisions
           WHERE run_id = ?
           ORDER BY symbol, agent_name""",
        (run_id,),
    )
    return [
        {
            "symbol": r["symbol"],
            "agent": r["agent_name"],
            "signal": r["signal"],
            "confidence": r["confidence"],
        }
        for r in rows
    ]


def _row_to_dict(row) -> dict[str, Any]:
    """Convert a sqlite3.Row to a dict, parsing raw_data JSON."""
    d = {
        "id": row["id"],
        "run_id": row["run_id"],
        "symbol": row["symbol"],
        "agent_name": row["agent_name"],
        "signal": row["signal"],
        "confidence": row["confidence"],
        "reasoning": row["reasoning"],
        "raw_data": None,
        "created_at": row["created_at"],
    }
    if row["raw_data"]:
        try:
            d["raw_data"] = json.loads(row["raw_data"])
        except (json.JSONDecodeError, TypeError):
            d["raw_data"] = row["raw_data"]
    return d
