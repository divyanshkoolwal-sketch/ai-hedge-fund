"""HedgeFundPipeline - main orchestrator that wires everything together."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from agents.base_agent import AgentOutput
from agents.earnings_call_agent import EarningsCallAgent
from agents.portfolio_manager_agent import PortfolioManagerAgent
from agents.quantitative_agent import QuantitativeAgent
from agents.risk_manager_agent import RiskManagerAgent
from agents.sec_filing_agent import SECFilingAgent
from agents.sentiment_agent import SentimentAgent
from agents.trade_executor_agent import TradeExecutorAgent
from config import Settings
from data.earnings_transcripts import EarningsTranscriptClient
from data.market_data import MarketDataClient
from data.news_feed import NewsFeedClient
from data.sec_edgar import SECEdgarClient
from rgos.config import RGOSConfig
from rgos.pipeline import RGOSPipeline
from storage.database import Database
from trading.portfolio import PortfolioState
from utils.formatters import format_currency
from utils.llm import LLMClient

logger = logging.getLogger(__name__)


class HedgeFundPipeline:
    """Orchestrates the full analysis and trading pipeline."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._run_id = ""

        # Storage
        self._db = Database(settings)

        # LLM
        self._llm = LLMClient(settings)

        # Data clients
        self._market_data = MarketDataClient(settings)
        self._sec_edgar = SECEdgarClient(settings, self._db)
        self._earnings = EarningsTranscriptClient(settings, self._db)
        self._news = NewsFeedClient(settings)

        # Analysis agents
        self._quant_agent = QuantitativeAgent(self._llm)
        self._sec_agent = SECFilingAgent(self._llm)
        self._earnings_agent = EarningsCallAgent(self._llm)
        self._sentiment_agent = SentimentAgent(self._llm)

        # Decision agents
        self._portfolio_manager = PortfolioManagerAgent(self._llm)
        self._risk_manager = RiskManagerAgent(
            max_position_pct=settings.max_position_pct,
            max_portfolio_risk=settings.max_portfolio_risk,
        )
        self._trade_executor = TradeExecutorAgent(settings, self._db)

        # RGOS ensemble layer
        self._rgos: RGOSPipeline | None = None

        # State
        self._portfolio = PortfolioState()

    def run(self, symbols: list[str]) -> dict[str, Any]:
        """Run the full pipeline for a list of symbols.

        Returns a summary dict with results per symbol.
        """
        self._run_id = str(uuid.uuid4())[:8]
        logger.info("=== Pipeline run %s started for %s ===", self._run_id, symbols)

        self._db.connect()

        # Initialize RGOS ensemble layer (uses DB for persistence)
        try:
            self._rgos = RGOSPipeline(config=RGOSConfig(), db=self._db)
        except Exception as exc:
            logger.warning("RGOS init failed, running without ensemble: %s", exc)
            self._rgos = None

        try:
            # Refresh portfolio state from Alpaca
            self._refresh_portfolio()

            # Save portfolio snapshot
            self._db.save_portfolio_snapshot(
                run_id=self._run_id,
                total_equity=self._portfolio.equity,
                cash=self._portfolio.cash,
                positions=self._portfolio.positions,
            )

            results = {}
            for symbol in symbols:
                logger.info("--- Processing %s ---", symbol)
                try:
                    result = self._process_symbol(symbol)
                    results[symbol] = result
                except Exception as exc:
                    logger.error("Failed to process %s: %s", symbol, exc, exc_info=True)
                    results[symbol] = {"error": str(exc)}

            logger.info("=== Pipeline run %s complete ===", self._run_id)
            return results
        finally:
            self._db.close()

    def _refresh_portfolio(self) -> None:
        """Fetch current account and positions from Alpaca."""
        try:
            account = self._trade_executor.get_account()
            positions = self._trade_executor.get_positions()
            self._portfolio = PortfolioState(
                equity=account["equity"],
                cash=account["cash"],
                buying_power=account["buying_power"],
                positions=positions,
            )
            logger.info(
                "Portfolio: equity=%s, cash=%s, positions=%d",
                format_currency(self._portfolio.equity),
                format_currency(self._portfolio.cash),
                len(positions),
            )
        except Exception as exc:
            logger.error("Failed to refresh portfolio: %s", exc)
            raise

    def _process_symbol(self, symbol: str) -> dict[str, Any]:
        """Run the full pipeline for a single symbol."""
        # 1. Ingest data
        data = self._ingest_data(symbol)

        # 2. Run analysis agents sequentially
        agent_outputs = self._run_analysis_agents(symbol, data)

        # 3. Log agent decisions
        for output in agent_outputs:
            self._db.save_agent_decision(
                run_id=self._run_id,
                symbol=symbol,
                agent_name=output.agent_name,
                signal=output.signal.value,
                confidence=output.confidence,
                reasoning=output.reasoning,
                raw_data=output.data,
            )

        # 4. RGOS ensemble layer (if available)
        rgos_result = None
        if self._rgos is not None:
            try:
                rgos_result = self._rgos.process(
                    symbol=symbol,
                    agent_outputs=agent_outputs,
                    quant_features=data,
                )
                logger.info(
                    "%s: RGOS -> action=%s p_ens=%.3f conf=%.3f regime=%s",
                    symbol,
                    rgos_result.final_action,
                    rgos_result.ensemble_prob,
                    rgos_result.final_confidence,
                    rgos_result.regime_id,
                )
            except Exception as exc:
                logger.warning("%s: RGOS failed, falling back to original PM: %s", symbol, exc)
                rgos_result = None

        # 5. Portfolio manager synthesizes signals (RGOS-aware if available)
        pm_data = {"agent_outputs": agent_outputs}
        if rgos_result is not None:
            pm_data["rgos"] = rgos_result
        pm_output = self._portfolio_manager.analyze(symbol, pm_data)
        self._db.save_agent_decision(
            run_id=self._run_id,
            symbol=symbol,
            agent_name=pm_output.agent_name,
            signal=pm_output.signal.value,
            confidence=pm_output.confidence,
            reasoning=pm_output.reasoning,
            raw_data=pm_output.data,
        )

        action = pm_output.data.get("action", "hold")
        logger.info(
            "%s: PM decision=%s (confidence=%.2f)", symbol, action, pm_output.confidence
        )

        # 6. Risk manager validates and sizes
        current_price = data.get("current_price", 0.0)
        position_values = {s: p.get("market_value", 0.0) for s, p in self._portfolio.positions.items()}

        risk_output = self._risk_manager.analyze(symbol, {
            "proposed_action": action,
            "confidence": pm_output.confidence,
            "price": current_price,
            "portfolio_equity": self._portfolio.equity,
            "portfolio_cash": self._portfolio.cash,
            "current_positions": position_values,
            "volatility": data.get("volatility"),
        })

        self._db.save_agent_decision(
            run_id=self._run_id,
            symbol=symbol,
            agent_name=risk_output.agent_name,
            signal=risk_output.signal.value,
            confidence=risk_output.confidence,
            reasoning=risk_output.reasoning,
            raw_data=risk_output.data,
        )

        approved = risk_output.data.get("approved", False)
        shares = risk_output.data.get("shares", 0)

        # 7. Execute trade if approved
        trade_output = None
        if approved and shares > 0:
            trade_output = self._trade_executor.analyze(symbol, {
                "action": action,
                "shares": shares,
                "run_id": self._run_id,
            })
            logger.info("%s: Trade executed - %s", symbol, trade_output.reasoning)
        else:
            logger.info("%s: No trade - %s", symbol, risk_output.reasoning)

        return {
            "action": action,
            "pm_confidence": pm_output.confidence,
            "risk_approved": approved,
            "shares": shares,
            "trade_executed": trade_output is not None and trade_output.data.get("order_id") is not None,
            "agent_signals": {o.agent_name: {"signal": o.signal.value, "confidence": o.confidence} for o in agent_outputs},
        }

    def _ingest_data(self, symbol: str) -> dict[str, Any]:
        """Gather all data for a symbol."""
        data: dict[str, Any] = {"symbol": symbol}

        # Market data (bars)
        try:
            bars = self._market_data.get_daily_bars(symbol, days=90)
            data["bars"] = bars
            if not bars.empty:
                data["current_price"] = float(bars["close"].iloc[-1])
                from trading.risk import compute_volatility
                data["volatility"] = compute_volatility(bars["close"].astype(float))
        except Exception as exc:
            logger.warning("Failed to fetch bars for %s: %s", symbol, exc)

        # Latest price (more accurate than last bar close)
        try:
            data["current_price"] = self._market_data.get_latest_price(symbol)
        except Exception:
            pass  # Fall back to bar close

        # SEC filings
        try:
            data["filings"] = self._sec_edgar.get_filings(symbol, count=2)
        except Exception as exc:
            logger.warning("Failed to fetch filings for %s: %s", symbol, exc)
            data["filings"] = []

        # Earnings transcripts
        try:
            data["transcripts"] = self._earnings.get_latest_transcript(symbol, count=2)
        except Exception as exc:
            logger.warning("Failed to fetch transcripts for %s: %s", symbol, exc)
            data["transcripts"] = []

        # News
        try:
            data["news"] = self._news.get_recent_news(symbol, days=7)
        except Exception as exc:
            logger.warning("Failed to fetch news for %s: %s", symbol, exc)
            data["news"] = []

        return data

    def _run_analysis_agents(self, symbol: str, data: dict[str, Any]) -> list[AgentOutput]:
        """Run all four analysis agents sequentially."""
        outputs = []

        for agent in [self._quant_agent, self._sec_agent, self._earnings_agent, self._sentiment_agent]:
            try:
                output = agent.analyze(symbol, data)
                outputs.append(output)
                logger.info(
                    "  %s: %s (confidence=%.2f)",
                    agent.name, output.signal.value, output.confidence,
                )
            except Exception as exc:
                logger.error("  %s failed: %s", agent.name, exc)
                from agents.base_agent import Signal
                outputs.append(AgentOutput(
                    agent_name=agent.name,
                    symbol=symbol,
                    signal=Signal.NEUTRAL,
                    confidence=0.0,
                    reasoning=f"Agent failed: {exc}",
                ))

        return outputs
