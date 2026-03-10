"""SQLite database wrapper with schema initialization."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from config import BASE_DIR, Settings

logger = logging.getLogger(__name__)


class Database:
    """Simple SQLite wrapper. Thread-safe for single-writer usage."""

    def __init__(self, settings: Settings) -> None:
        self._db_path = settings.db_path
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        """Open the database connection and initialize schema."""
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()
        logger.info("Database connected: %s", self._db_path)

    def _init_schema(self) -> None:
        """Run schema.sql to create tables if they don't exist."""
        schema_path = BASE_DIR / "schema.sql"
        schema_sql = schema_path.read_text()
        self._conn.executescript(schema_sql)
        self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._conn

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def executemany(self, sql: str, params_list: list[tuple]) -> sqlite3.Cursor:
        return self.conn.executemany(sql, params_list)

    def commit(self) -> None:
        self.conn.commit()

    def fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    # -- Domain helpers --

    def save_agent_decision(
        self,
        run_id: str,
        symbol: str,
        agent_name: str,
        signal: str,
        confidence: float,
        reasoning: str,
        raw_data: dict[str, Any] | None = None,
    ) -> None:
        self.execute(
            """INSERT INTO agent_decisions (run_id, symbol, agent_name, signal, confidence, reasoning, raw_data)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, symbol, agent_name, signal, confidence, reasoning, json.dumps(raw_data) if raw_data else None),
        )
        self.commit()

    def save_trade(
        self,
        run_id: str,
        symbol: str,
        side: str,
        qty: float,
        order_type: str = "market",
        alpaca_order_id: str | None = None,
        status: str = "pending",
    ) -> int:
        cursor = self.execute(
            """INSERT INTO trade_history (run_id, symbol, side, qty, order_type, status, alpaca_order_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, symbol, side, qty, order_type, status, alpaca_order_id),
        )
        self.commit()
        return cursor.lastrowid

    def update_trade_status(self, trade_id: int, status: str, filled_price: float | None = None) -> None:
        self.execute(
            """UPDATE trade_history SET status = ?, filled_price = ?, updated_at = datetime('now')
               WHERE id = ?""",
            (status, filled_price, trade_id),
        )
        self.commit()

    def save_portfolio_snapshot(self, run_id: str, total_equity: float, cash: float, positions: dict) -> None:
        self.execute(
            """INSERT INTO portfolio_snapshots (run_id, total_equity, cash, positions_json)
               VALUES (?, ?, ?, ?)""",
            (run_id, total_equity, cash, json.dumps(positions)),
        )
        self.commit()

    def get_cached_filing(self, symbol: str, filing_type: str) -> sqlite3.Row | None:
        return self.fetchone(
            """SELECT * FROM filings_cache WHERE symbol = ? AND filing_type = ?
               ORDER BY filing_date DESC LIMIT 1""",
            (symbol, filing_type),
        )

    def cache_filing(self, symbol: str, filing_type: str, filing_date: str, content_hash: str, summary: str) -> None:
        self.execute(
            """INSERT OR REPLACE INTO filings_cache (symbol, filing_type, filing_date, content_hash, summary)
               VALUES (?, ?, ?, ?, ?)""",
            (symbol, filing_type, filing_date, content_hash, summary),
        )
        self.commit()

    def get_cached_transcript(self, symbol: str, year: int, quarter: int) -> sqlite3.Row | None:
        return self.fetchone(
            """SELECT * FROM earnings_transcripts WHERE symbol = ? AND fiscal_year = ? AND fiscal_quarter = ?""",
            (symbol, year, quarter),
        )

    def cache_transcript(self, symbol: str, year: int, quarter: int, text: str, summary: str) -> None:
        self.execute(
            """INSERT OR REPLACE INTO earnings_transcripts (symbol, fiscal_year, fiscal_quarter, transcript_text, summary)
               VALUES (?, ?, ?, ?, ?)""",
            (symbol, year, quarter, text, summary),
        )
        self.commit()
