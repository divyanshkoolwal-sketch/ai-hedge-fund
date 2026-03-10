"""Agent unit tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from agents.base_agent import AgentOutput, Signal
from agents.quantitative_agent import QuantitativeAgent
from agents.sec_filing_agent import SECFilingAgent
from agents.earnings_call_agent import EarningsCallAgent
from agents.sentiment_agent import SentimentAgent
from agents.risk_manager_agent import RiskManagerAgent
from agents.portfolio_manager_agent import PortfolioManagerAgent


class TestQuantitativeAgent:
    def test_analyze_with_bars(self, mock_llm, sample_bars):
        agent = QuantitativeAgent(mock_llm)
        result = agent.analyze("AAPL", {"bars": sample_bars})
        assert isinstance(result, AgentOutput)
        assert result.signal == Signal.BULLISH
        assert result.confidence == 0.75
        assert result.agent_name == "QuantitativeAgent"

    def test_analyze_no_bars(self, mock_llm):
        agent = QuantitativeAgent(mock_llm)
        result = agent.analyze("AAPL", {"bars": pd.DataFrame()})
        assert result.signal == Signal.NEUTRAL
        assert result.confidence == 0.1

    def test_compute_metrics(self, mock_llm, sample_bars):
        agent = QuantitativeAgent(mock_llm)
        metrics = agent._compute_metrics(sample_bars)
        assert "current_price" in metrics
        assert "rsi_14" in metrics
        assert "sma_20" in metrics
        assert 0 <= metrics["rsi_14"] <= 100

    def test_fallback_on_llm_failure(self, sample_bars):
        llm = MagicMock()
        llm.query_json.side_effect = Exception("API error")
        agent = QuantitativeAgent(llm)
        result = agent.analyze("AAPL", {"bars": sample_bars})
        assert result.signal in (Signal.BULLISH, Signal.BEARISH, Signal.NEUTRAL)
        assert "Fallback" in result.reasoning


class TestSECFilingAgent:
    def test_analyze_with_filings(self, mock_llm):
        agent = SECFilingAgent(mock_llm)
        data = {
            "filings": [
                {"filing_type": "10-K", "filing_date": "2024-01-15", "content": "Annual report content..."},
            ]
        }
        result = agent.analyze("AAPL", data)
        assert result.signal == Signal.BULLISH
        assert result.agent_name == "SECFilingAgent"

    def test_analyze_no_filings(self, mock_llm):
        agent = SECFilingAgent(mock_llm)
        result = agent.analyze("AAPL", {"filings": []})
        assert result.signal == Signal.NEUTRAL
        assert result.confidence == 0.1


class TestEarningsCallAgent:
    def test_analyze_with_transcripts(self, mock_llm):
        agent = EarningsCallAgent(mock_llm)
        data = {
            "transcripts": [
                {"year": 2024, "quarter": 3, "transcript": "Earnings call content..."},
            ]
        }
        result = agent.analyze("AAPL", data)
        assert result.signal == Signal.BULLISH
        assert result.agent_name == "EarningsCallAgent"

    def test_analyze_no_transcripts(self, mock_llm):
        agent = EarningsCallAgent(mock_llm)
        result = agent.analyze("AAPL", {"transcripts": []})
        assert result.signal == Signal.NEUTRAL


class TestSentimentAgent:
    def test_analyze_with_news(self, mock_llm):
        agent = SentimentAgent(mock_llm)
        data = {
            "news": [
                {"headline": "AAPL beats earnings", "summary": "Strong quarter", "source": "Reuters", "created_at": "2024-01-15"},
            ]
        }
        result = agent.analyze("AAPL", data)
        assert result.signal == Signal.BULLISH

    def test_analyze_no_news(self, mock_llm):
        agent = SentimentAgent(mock_llm)
        result = agent.analyze("AAPL", {"news": []})
        assert result.signal == Signal.NEUTRAL


class TestRiskManagerAgent:
    def test_approve_buy(self):
        agent = RiskManagerAgent(max_position_pct=0.10, max_portfolio_risk=0.50)
        result = agent.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
        })
        assert result.data["approved"] is True
        assert result.data["shares"] > 0

    def test_reject_insufficient_cash(self):
        agent = RiskManagerAgent()
        result = agent.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 10.0,
            "current_positions": {},
        })
        assert result.data["approved"] is False

    def test_reject_max_exposure(self):
        agent = RiskManagerAgent(max_portfolio_risk=0.20)
        result = agent.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {"MSFT": 15_000, "GOOGL": 10_000},
        })
        # 25% exposure > 20% limit
        assert result.data["approved"] is False

    def test_sell_existing_position(self):
        agent = RiskManagerAgent()
        result = agent.analyze("AAPL", {
            "proposed_action": "sell",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {"AAPL": 5_000},
        })
        assert result.data["approved"] is True

    def test_sell_no_position(self):
        agent = RiskManagerAgent()
        result = agent.analyze("AAPL", {
            "proposed_action": "sell",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
        })
        assert result.data["approved"] is False

    def test_hold_no_trade(self):
        agent = RiskManagerAgent()
        result = agent.analyze("AAPL", {
            "proposed_action": "hold",
            "confidence": 0.5,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
        })
        assert result.data["approved"] is False

    def test_volatility_adjustment(self):
        agent = RiskManagerAgent(max_position_pct=0.10)
        result_normal = agent.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
            "volatility": 0.2,
        })
        result_volatile = agent.analyze("AAPL", {
            "proposed_action": "buy",
            "confidence": 0.8,
            "price": 150.0,
            "portfolio_equity": 100_000,
            "portfolio_cash": 50_000,
            "current_positions": {},
            "volatility": 0.5,
        })
        # High volatility should result in fewer shares
        assert result_volatile.data["shares"] < result_normal.data["shares"]


class TestPortfolioManagerAgent:
    def test_consensus_buy(self, mock_llm, sample_agent_outputs):
        mock_llm.query_json.return_value = {
            "action": "buy",
            "confidence": 0.75,
            "reasoning": "Strong consensus across agents.",
        }
        agent = PortfolioManagerAgent(mock_llm)
        result = agent.analyze("AAPL", {"agent_outputs": sample_agent_outputs})
        assert result.data["action"] == "buy"

    def test_no_consensus_hold(self, mock_llm):
        outputs = [
            AgentOutput("Quant", "AAPL", Signal.BULLISH, 0.5, "Weak bullish"),
            AgentOutput("SEC", "AAPL", Signal.BEARISH, 0.4, "Weak bearish"),
            AgentOutput("Earnings", "AAPL", Signal.NEUTRAL, 0.3, "Neutral"),
            AgentOutput("Sentiment", "AAPL", Signal.NEUTRAL, 0.3, "Neutral"),
        ]
        agent = PortfolioManagerAgent(mock_llm)
        result = agent.analyze("AAPL", {"agent_outputs": outputs})
        assert result.signal == Signal.NEUTRAL
        assert "HOLD" in result.reasoning or result.data.get("action") == "hold"

    def test_no_outputs(self, mock_llm):
        agent = PortfolioManagerAgent(mock_llm)
        result = agent.analyze("AAPL", {"agent_outputs": []})
        assert result.signal == Signal.NEUTRAL
        assert result.confidence == 0.0
