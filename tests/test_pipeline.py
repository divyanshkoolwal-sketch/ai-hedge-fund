"""Pipeline integration tests."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agents.base_agent import AgentOutput, Signal
from storage.database import Database
from utils.formatters import format_currency, format_pct, safe_float, truncate_text


class TestDatabase:
    def test_connect_and_schema(self, db):
        """Verify schema is initialized."""
        tables = db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        table_names = [t["name"] for t in tables]
        assert "agent_decisions" in table_names
        assert "trade_history" in table_names
        assert "portfolio_snapshots" in table_names
        assert "filings_cache" in table_names
        assert "earnings_transcripts" in table_names

    def test_save_and_fetch_agent_decision(self, db):
        db.save_agent_decision(
            run_id="test-run",
            symbol="AAPL",
            agent_name="TestAgent",
            signal="BULLISH",
            confidence=0.85,
            reasoning="Test reasoning",
            raw_data={"key": "value"},
        )
        rows = db.fetchall("SELECT * FROM agent_decisions WHERE run_id = ?", ("test-run",))
        assert len(rows) == 1
        assert rows[0]["signal"] == "BULLISH"
        assert rows[0]["confidence"] == 0.85

    def test_save_trade(self, db):
        trade_id = db.save_trade(
            run_id="test-run",
            symbol="AAPL",
            side="buy",
            qty=10,
            order_type="market",
            alpaca_order_id="order-123",
        )
        assert trade_id > 0

        db.update_trade_status(trade_id, "filled", 150.50)
        row = db.fetchone("SELECT * FROM trade_history WHERE id = ?", (trade_id,))
        assert row["status"] == "filled"
        assert row["filled_price"] == 150.50

    def test_save_portfolio_snapshot(self, db):
        db.save_portfolio_snapshot(
            run_id="test-run",
            total_equity=100_000,
            cash=50_000,
            positions={"AAPL": {"qty": 50, "market_value": 10_000}},
        )
        row = db.fetchone("SELECT * FROM portfolio_snapshots WHERE run_id = ?", ("test-run",))
        assert row["total_equity"] == 100_000
        positions = json.loads(row["positions_json"])
        assert "AAPL" in positions

    def test_filing_cache(self, db):
        db.cache_filing("AAPL", "10-K", "2024-01-15", "hash123", "Filing summary")
        cached = db.get_cached_filing("AAPL", "10-K")
        assert cached is not None
        assert cached["summary"] == "Filing summary"

    def test_transcript_cache(self, db):
        db.cache_transcript("AAPL", 2024, 3, "Transcript text", "Summary")
        cached = db.get_cached_transcript("AAPL", 2024, 3)
        assert cached["transcript_text"] == "Transcript text"
        assert cached["summary"] == "Summary"


class TestFormatters:
    def test_truncate_text_short(self):
        assert truncate_text("hello", 100) == "hello"

    def test_truncate_text_long(self):
        text = "x" * 200
        result = truncate_text(text, max_chars=100)
        assert len(result) < 200
        assert "TRUNCATED" in result

    def test_format_currency(self):
        assert format_currency(1_500_000) == "$1.50M"
        assert format_currency(50_000) == "$50.00K"
        assert format_currency(500) == "$500.00"

    def test_format_pct(self):
        assert format_pct(0.1234) == "12.34%"
        assert format_pct(0.1, 1) == "10.0%"

    def test_safe_float(self):
        assert safe_float("3.14") == 3.14
        assert safe_float(None) == 0.0
        assert safe_float("invalid") == 0.0
        assert safe_float(42) == 42.0


class TestAgentOutput:
    def test_confidence_clamping(self):
        output = AgentOutput("Test", "AAPL", Signal.BULLISH, 1.5, "High")
        assert output.confidence == 1.0

        output2 = AgentOutput("Test", "AAPL", Signal.BEARISH, -0.5, "Low")
        assert output2.confidence == 0.0
