"""JSON API endpoints for the dashboard."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from dashboard.services import (
    decisions_service,
    portfolio_service,
    trades_service,
    pipeline_service,
)

api_bp = Blueprint("api", __name__)


# --- Portfolio ----------------------------------------------------------------

@api_bp.route("/portfolio/summary")
def portfolio_summary():
    settings = current_app.config["settings"]
    db = current_app.config["db"]
    data = portfolio_service.get_portfolio_summary(settings, db)
    return jsonify(data)


@api_bp.route("/portfolio/snapshots")
def portfolio_snapshots():
    db = current_app.config["db"]
    limit = request.args.get("limit", 50, type=int)
    data = portfolio_service.get_portfolio_snapshots(db, limit=limit)
    return jsonify(data)


@api_bp.route("/portfolio/positions")
def portfolio_positions():
    settings = current_app.config["settings"]
    data = portfolio_service.get_live_positions(settings)
    return jsonify(data)


# --- Decisions ----------------------------------------------------------------

@api_bp.route("/decisions/symbols")
def decision_symbols():
    db = current_app.config["db"]
    data = decisions_service.get_symbols_with_decisions(db)
    return jsonify(data)


@api_bp.route("/decisions/heatmap")
def decisions_heatmap():
    db = current_app.config["db"]
    data = decisions_service.get_signal_heatmap(db)
    return jsonify(data)


@api_bp.route("/decisions/latest")
def decisions_latest():
    db = current_app.config["db"]
    data = decisions_service.get_all_latest_decisions(db)
    return jsonify(data)


@api_bp.route("/decisions/<symbol>")
def decisions_for_symbol(symbol):
    db = current_app.config["db"]
    data = decisions_service.get_latest_decisions_for_symbol(db, symbol.upper())
    return jsonify(data)


@api_bp.route("/decisions/<symbol>/history")
def decisions_history(symbol):
    db = current_app.config["db"]
    limit = request.args.get("limit", 50, type=int)
    data = decisions_service.get_decision_history(db, symbol.upper(), limit=limit)
    return jsonify(data)


# --- Trades -------------------------------------------------------------------

@api_bp.route("/trades")
def trades_list():
    db = current_app.config["db"]
    symbol = request.args.get("symbol")
    side = request.args.get("side")
    limit = request.args.get("limit", 100, type=int)
    data = trades_service.get_trades(db, symbol=symbol, side=side, limit=limit)
    return jsonify(data)


@api_bp.route("/trades/summary")
def trades_summary():
    db = current_app.config["db"]
    data = trades_service.get_trade_summary(db)
    return jsonify(data)


@api_bp.route("/trades/frequency")
def trades_frequency():
    db = current_app.config["db"]
    data = trades_service.get_trade_frequency(db)
    return jsonify(data)


@api_bp.route("/trades/symbols")
def traded_symbols():
    db = current_app.config["db"]
    data = trades_service.get_traded_symbols(db)
    return jsonify(data)


# --- Pipeline -----------------------------------------------------------------

@api_bp.route("/pipeline/status")
def pipeline_status():
    data = pipeline_service.get_pipeline_state()
    return jsonify(data)


@api_bp.route("/pipeline/run", methods=["POST"])
def pipeline_run():
    settings = current_app.config["settings"]
    body = request.get_json(silent=True) or {}
    symbols = body.get("symbols", [])
    if not symbols:
        return jsonify({"error": "No symbols provided"}), 400

    # Sanitize
    symbols = [s.strip().upper() for s in symbols if s.strip()]
    if not symbols:
        return jsonify({"error": "No valid symbols"}), 400

    started = pipeline_service.start_pipeline(settings, symbols)
    if not started:
        return jsonify({"error": "Pipeline already running"}), 409

    return jsonify({"status": "started", "symbols": symbols})


@api_bp.route("/scheduler/status")
def scheduler_status():
    data = pipeline_service.get_scheduler_state()
    return jsonify(data)


@api_bp.route("/scheduler/start", methods=["POST"])
def scheduler_start():
    settings = current_app.config["settings"]
    body = request.get_json(silent=True) or {}
    symbols = body.get("symbols", [])
    interval = body.get("interval_minutes", 60)

    if not symbols:
        return jsonify({"error": "No symbols provided"}), 400

    symbols = [s.strip().upper() for s in symbols if s.strip()]
    if not symbols:
        return jsonify({"error": "No valid symbols"}), 400

    interval = max(5, min(1440, int(interval)))  # clamp 5min - 24hr

    started = pipeline_service.start_scheduler(settings, symbols, interval)
    if not started:
        return jsonify({"error": "Scheduler already running"}), 409

    return jsonify({"status": "started", "symbols": symbols, "interval_minutes": interval})


@api_bp.route("/scheduler/stop", methods=["POST"])
def scheduler_stop():
    stopped = pipeline_service.stop_scheduler()
    if not stopped:
        return jsonify({"error": "Scheduler not running"}), 400
    return jsonify({"status": "stopped"})


# --- Settings -----------------------------------------------------------------

@api_bp.route("/settings")
def get_settings():
    settings = current_app.config["settings"]
    return jsonify({
        "alpaca_api_key": _mask(settings.alpaca_api_key),
        "alpaca_secret_key": _mask(settings.alpaca_secret_key),
        "alpaca_base_url": settings.alpaca_base_url,
        "anthropic_api_key": _mask(settings.anthropic_api_key),
        "fmp_api_key": _mask(settings.fmp_api_key) if settings.fmp_api_key else "",
        "claude_model": settings.claude_model,
        "max_position_pct": settings.max_position_pct,
        "max_portfolio_risk": settings.max_portfolio_risk,
        "db_path": str(settings.db_path),
        "log_level": settings.log_level,
    })


def _mask(value: str) -> str:
    """Mask an API key, showing only first 4 and last 4 chars."""
    if not value or len(value) <= 8:
        return "****"
    return value[:4] + "****" + value[-4:]
