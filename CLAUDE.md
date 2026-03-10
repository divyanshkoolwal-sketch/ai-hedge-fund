# AI-Native Hedge Fund

## Project Overview
Full AI-native hedge fund system using specialized agent swarms that analyze SEC filings, earnings calls, news, and quantitative data to make autonomous trading decisions on US equities via Alpaca paper trading.

## Tech Stack
- Python 3.11+, Claude API (Anthropic), Alpaca-py (trading + market data)
- edgartools (SEC EDGAR filings), Financial Modeling Prep (earnings transcripts)
- pandas (financial computations), SQLite (persistence), APScheduler (scheduling)

## Architecture

### Data Flow
```
main.py → HedgeFundPipeline.run(symbols)
  ├── Refresh portfolio from Alpaca
  └── For each symbol:
      ├── Ingest data (SEC, FMP, Alpaca bars, Alpaca news)
      ├── Run 4 analysis agents → AgentOutput(signal, confidence, reasoning)
      ├── PortfolioManagerAgent → Synthesize → buy/sell/hold
      ├── RiskManagerAgent → Validate limits, compute position size
      └── TradeExecutorAgent → Submit order to Alpaca
```

### Key Design Decisions
- **RiskManagerAgent and TradeExecutorAgent do NOT use LLM** - deterministic
- **QuantitativeAgent** computes metrics with pandas, uses LLM only for synthesis
- **Portfolio Manager requires 2+ agents agreeing with >0.6 confidence** to act
- **Sequential symbol processing** for Claude API rate limits

## Commands
```bash
# Run once (paper trading)
python main.py --mode paper --run-once --symbols "AAPL,MSFT"

# Scheduled daily
python main.py --mode paper --schedule "09:35" --symbols "AAPL,MSFT,GOOGL"

# Tests
pytest tests/ -v
```

## Environment Variables
Copy `.env.example` to `.env` and fill in:
- `ANTHROPIC_API_KEY` - required
- `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` - required (paper trading)
- `FMP_API_KEY` - optional (earnings transcripts)

## Code Conventions
- All agents inherit from `BaseAgent` and return `AgentOutput`
- LLM agents instruct Claude to return raw JSON (no markdown fences)
- `utils/llm.py` handles retry logic and JSON parsing
- Database operations go through `storage/database.py`
- Every agent decision is logged to `agent_decisions` table
