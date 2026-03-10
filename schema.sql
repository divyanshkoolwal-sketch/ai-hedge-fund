-- SEC filings cache
CREATE TABLE IF NOT EXISTS filings_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    filing_type TEXT NOT NULL,
    filing_date TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    summary TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(symbol, filing_type, filing_date)
);

-- Earnings transcripts cache
CREATE TABLE IF NOT EXISTS earnings_transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    fiscal_quarter INTEGER NOT NULL,
    transcript_text TEXT,
    summary TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(symbol, fiscal_year, fiscal_quarter)
);

-- Agent decisions log
CREATE TABLE IF NOT EXISTS agent_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    signal TEXT NOT NULL CHECK(signal IN ('BULLISH', 'BEARISH', 'NEUTRAL')),
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    reasoning TEXT,
    raw_data TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Trade history
CREATE TABLE IF NOT EXISTS trade_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('buy', 'sell')),
    qty REAL NOT NULL,
    order_type TEXT NOT NULL DEFAULT 'market',
    status TEXT NOT NULL DEFAULT 'pending',
    alpaca_order_id TEXT,
    filled_price REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Portfolio snapshots
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    total_equity REAL NOT NULL,
    cash REAL NOT NULL,
    positions_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_filings_symbol ON filings_cache(symbol);
CREATE INDEX IF NOT EXISTS idx_transcripts_symbol ON earnings_transcripts(symbol);
CREATE INDEX IF NOT EXISTS idx_decisions_run ON agent_decisions(run_id);
CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON agent_decisions(symbol);
CREATE INDEX IF NOT EXISTS idx_trades_run ON trade_history(run_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_run ON portfolio_snapshots(run_id);

-- =====================================================================
-- RGOS (Regime-Gated Online Stacking) tables
-- =====================================================================

-- Per-agent predictions with calibrated probabilities
CREATE TABLE IF NOT EXISTS rgos_agent_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    agent_name TEXT NOT NULL,
    direction_prob_raw REAL,
    direction_prob_cal REAL,
    expected_return_raw REAL,
    uncertainty_raw REAL,
    agent_signal_original TEXT,
    agent_conf_original REAL,
    regime_id TEXT,
    calibration_status TEXT DEFAULT 'ok',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(date, symbol, horizon, agent_name)
);

-- Realized outcomes for label maturation
CREATE TABLE IF NOT EXISTS rgos_realized_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    realized_return REAL,
    y_label INTEGER,
    computed_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(date, symbol, horizon)
);

-- Online weights per (regime, horizon, agent)
CREATE TABLE IF NOT EXISTS rgos_regime_weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    regime_id TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    agent_name TEXT NOT NULL,
    weight REAL NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(regime_id, horizon, agent_name)
);

-- Agent signal correlation matrices
CREATE TABLE IF NOT EXISTS rgos_agent_correlations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of_date TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    matrix_json TEXT NOT NULL,
    agent_names_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Serialized calibration models
CREATE TABLE IF NOT EXISTS rgos_calibration_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    model_blob BLOB,
    trained_at TEXT NOT NULL DEFAULT (datetime('now')),
    metrics_json TEXT,
    UNIQUE(agent_name, horizon)
);

CREATE INDEX IF NOT EXISTS idx_rgos_pred_date ON rgos_agent_predictions(date, symbol);
CREATE INDEX IF NOT EXISTS idx_rgos_outcomes_date ON rgos_realized_outcomes(date, symbol);
CREATE INDEX IF NOT EXISTS idx_rgos_weights_regime ON rgos_regime_weights(regime_id, horizon);
