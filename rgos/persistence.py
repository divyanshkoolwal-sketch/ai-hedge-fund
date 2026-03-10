"""RGOS persistence layer for predictions, outcomes, weights, calibrators."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from storage.database import Database

logger = logging.getLogger(__name__)

# Schema for RGOS tables (additive; will not break existing schema)
RGOS_SCHEMA = """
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

CREATE TABLE IF NOT EXISTS rgos_regime_weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    regime_id TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    agent_name TEXT NOT NULL,
    weight REAL NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(regime_id, horizon, agent_name)
);

CREATE TABLE IF NOT EXISTS rgos_agent_correlations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of_date TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    matrix_json TEXT NOT NULL,
    agent_names_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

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
"""


class RGOSPersistence:
    """Persistence layer for all RGOS state."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._init_schema()

    def _init_schema(self) -> None:
        """Create RGOS tables if they don't exist."""
        try:
            self._db.conn.executescript(RGOS_SCHEMA)
            self._db.commit()
        except Exception as exc:
            logger.error("Failed to init RGOS schema: %s", exc)

    # --- Agent Predictions ----------------------------------------------------

    def save_prediction(
        self,
        date: str,
        symbol: str,
        horizon: int,
        agent_name: str,
        direction_prob_raw: float | None,
        direction_prob_cal: float | None,
        expected_return_raw: float | None,
        uncertainty_raw: float | None,
        agent_signal_original: str,
        agent_conf_original: float,
        regime_id: str,
        calibration_status: str = "ok",
    ) -> None:
        self._db.execute(
            """INSERT OR REPLACE INTO rgos_agent_predictions
               (date, symbol, horizon, agent_name,
                direction_prob_raw, direction_prob_cal, expected_return_raw,
                uncertainty_raw, agent_signal_original, agent_conf_original,
                regime_id, calibration_status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (date, symbol, horizon, agent_name,
             direction_prob_raw, direction_prob_cal, expected_return_raw,
             uncertainty_raw, agent_signal_original, agent_conf_original,
             regime_id, calibration_status),
        )
        self._db.commit()

    def get_predictions_for_calibration(
        self, agent_name: str, horizon: int, limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Get historical predictions joined with outcomes for calibrator fitting."""
        rows = self._db.fetchall(
            """SELECT p.direction_prob_raw, o.y_label
               FROM rgos_agent_predictions p
               JOIN rgos_realized_outcomes o
                 ON p.date = o.date AND p.symbol = o.symbol AND p.horizon = o.horizon
               WHERE p.agent_name = ? AND p.horizon = ?
                 AND o.y_label IS NOT NULL
               ORDER BY p.date DESC
               LIMIT ?""",
            (agent_name, horizon, limit),
        )
        return [{"prob_raw": r["direction_prob_raw"], "label": r["y_label"]} for r in rows]

    def get_predictions_for_weight_update(
        self, date: str, symbol: str, horizon: int,
    ) -> list[dict[str, Any]]:
        """Get predictions for a specific date/symbol for weight update."""
        rows = self._db.fetchall(
            """SELECT agent_name, direction_prob_cal, regime_id
               FROM rgos_agent_predictions
               WHERE date = ? AND symbol = ? AND horizon = ?""",
            (date, symbol, horizon),
        )
        return [
            {"agent_name": r["agent_name"], "prob_cal": r["direction_prob_cal"],
             "regime_id": r["regime_id"]}
            for r in rows
        ]

    # --- Realized Outcomes ----------------------------------------------------

    def save_outcome(
        self,
        date: str,
        symbol: str,
        horizon: int,
        realized_return: float,
        y_label: int,
    ) -> None:
        self._db.execute(
            """INSERT OR REPLACE INTO rgos_realized_outcomes
               (date, symbol, horizon, realized_return, y_label)
               VALUES (?, ?, ?, ?, ?)""",
            (date, symbol, horizon, realized_return, y_label),
        )
        self._db.commit()

    def get_pending_labels(self, horizon: int, current_date: str) -> list[dict[str, Any]]:
        """Find predictions from H days ago that need labels."""
        rows = self._db.fetchall(
            """SELECT DISTINCT p.date, p.symbol
               FROM rgos_agent_predictions p
               LEFT JOIN rgos_realized_outcomes o
                 ON p.date = o.date AND p.symbol = o.symbol AND p.horizon = o.horizon
               WHERE p.horizon = ?
                 AND o.id IS NULL
                 AND julianday(?) - julianday(p.date) >= ?
               ORDER BY p.date""",
            (horizon, current_date, horizon),
        )
        return [{"date": r["date"], "symbol": r["symbol"]} for r in rows]

    # --- Regime Weights -------------------------------------------------------

    def save_weights(
        self, regime_id: str, horizon: int, weights: dict[str, float],
    ) -> None:
        for agent, w in weights.items():
            self._db.execute(
                """INSERT OR REPLACE INTO rgos_regime_weights
                   (regime_id, horizon, agent_name, weight)
                   VALUES (?, ?, ?, ?)""",
                (regime_id, horizon, agent, w),
            )
        self._db.commit()

    def load_weights(self, regime_id: str, horizon: int) -> dict[str, float]:
        rows = self._db.fetchall(
            """SELECT agent_name, weight FROM rgos_regime_weights
               WHERE regime_id = ? AND horizon = ?""",
            (regime_id, horizon),
        )
        return {r["agent_name"]: r["weight"] for r in rows}

    def load_all_weights(self) -> dict[tuple[str, int], dict[str, float]]:
        rows = self._db.fetchall("SELECT * FROM rgos_regime_weights")
        result: dict[tuple[str, int], dict[str, float]] = {}
        for r in rows:
            key = (r["regime_id"], r["horizon"])
            if key not in result:
                result[key] = {}
            result[key][r["agent_name"]] = r["weight"]
        return result

    # --- Correlations ---------------------------------------------------------

    def save_correlation(
        self, as_of_date: str, horizon: int, symbol: str,
        matrix_data: dict[str, Any],
    ) -> None:
        self._db.execute(
            """INSERT INTO rgos_agent_correlations
               (as_of_date, horizon, symbol, matrix_json, agent_names_json)
               VALUES (?, ?, ?, ?, ?)""",
            (as_of_date, horizon, symbol,
             json.dumps(matrix_data.get("matrix", [])),
             json.dumps(matrix_data.get("agent_names", []))),
        )
        self._db.commit()

    # --- Calibration Models ---------------------------------------------------

    def save_calibration_model(
        self, agent_name: str, horizon: int, model_blob: bytes,
        metrics: dict[str, Any],
    ) -> None:
        self._db.execute(
            """INSERT OR REPLACE INTO rgos_calibration_models
               (agent_name, horizon, model_blob, metrics_json)
               VALUES (?, ?, ?, ?)""",
            (agent_name, horizon, model_blob, json.dumps(metrics)),
        )
        self._db.commit()

    def load_calibration_models(self) -> dict[tuple[str, int], bytes]:
        rows = self._db.fetchall("SELECT * FROM rgos_calibration_models")
        return {
            (r["agent_name"], r["horizon"]): r["model_blob"]
            for r in rows if r["model_blob"]
        }

    def load_calibration_metrics(self) -> dict[tuple[str, int], dict]:
        rows = self._db.fetchall("SELECT * FROM rgos_calibration_models")
        result = {}
        for r in rows:
            key = (r["agent_name"], r["horizon"])
            try:
                result[key] = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
            except (json.JSONDecodeError, TypeError):
                result[key] = {}
        return result
