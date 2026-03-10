"""Shared test fixtures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

# Set dummy env vars before importing config
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key")
os.environ.setdefault("ALPACA_API_KEY", "PK-test-key")
os.environ.setdefault("ALPACA_SECRET_KEY", "test-secret-key")
os.environ.setdefault("FMP_API_KEY", "test-fmp-key")

from agents.base_agent import AgentOutput, Signal
from config import Settings
from storage.database import Database


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with a temp DB path."""
    return Settings(
        anthropic_api_key="sk-ant-test-key",
        alpaca_api_key="PK-test-key",
        alpaca_secret_key="test-secret-key",
        fmp_api_key="test-fmp-key",
        db_path=tmp_path / "test.db",
    )


@pytest.fixture
def db(settings: Settings) -> Database:
    """Initialized in-memory database."""
    database = Database(settings)
    database.connect()
    yield database
    database.close()


@pytest.fixture
def mock_llm() -> MagicMock:
    """Mock LLM client."""
    llm = MagicMock()
    llm.query.return_value = "test response"
    llm.query_json.return_value = {
        "signal": "BULLISH",
        "confidence": 0.75,
        "reasoning": "Test reasoning",
    }
    return llm


@pytest.fixture
def sample_bars() -> pd.DataFrame:
    """Sample OHLCV DataFrame for testing."""
    import numpy as np

    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    close = 150 + np.cumsum(np.random.randn(60) * 2)
    return pd.DataFrame(
        {
            "open": close - np.random.rand(60),
            "high": close + np.random.rand(60) * 2,
            "low": close - np.random.rand(60) * 2,
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, 60).astype(float),
            "vwap": close + np.random.randn(60) * 0.5,
        },
        index=dates,
    )


@pytest.fixture
def sample_agent_outputs() -> list[AgentOutput]:
    """Sample agent outputs for portfolio manager tests."""
    return [
        AgentOutput(
            agent_name="QuantitativeAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.8,
            reasoning="Strong momentum and RSI suggests upside.",
        ),
        AgentOutput(
            agent_name="SECFilingAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.7,
            reasoning="Revenue growth and strong balance sheet.",
        ),
        AgentOutput(
            agent_name="EarningsCallAgent",
            symbol="AAPL",
            signal=Signal.NEUTRAL,
            confidence=0.5,
            reasoning="Mixed guidance, management cautious.",
        ),
        AgentOutput(
            agent_name="SentimentAgent",
            symbol="AAPL",
            signal=Signal.BULLISH,
            confidence=0.65,
            reasoning="Positive news coverage and analyst upgrades.",
        ),
    ]
