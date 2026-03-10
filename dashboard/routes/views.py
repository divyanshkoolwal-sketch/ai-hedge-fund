"""HTML view routes for the dashboard."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template

from dashboard.services import decisions_service

views_bp = Blueprint("views", __name__)


@views_bp.route("/")
def dashboard():
    db = current_app.config["db"]
    symbols = decisions_service.get_symbols_with_decisions(db)
    return render_template("dashboard.html", symbols=symbols, active_page="dashboard")


@views_bp.route("/analysis/<symbol>")
def analysis(symbol):
    db = current_app.config["db"]
    symbols = decisions_service.get_symbols_with_decisions(db)
    return render_template(
        "analysis.html",
        symbol=symbol.upper(),
        symbols=symbols,
        active_page="analysis",
    )


@views_bp.route("/trades")
def trades():
    db = current_app.config["db"]
    symbols = decisions_service.get_symbols_with_decisions(db)
    return render_template("trades.html", symbols=symbols, active_page="trades")


@views_bp.route("/run")
def run_pipeline():
    db = current_app.config["db"]
    symbols = decisions_service.get_symbols_with_decisions(db)
    return render_template("run.html", symbols=symbols, active_page="run")


@views_bp.route("/settings")
def settings():
    db = current_app.config["db"]
    symbols = decisions_service.get_symbols_with_decisions(db)
    return render_template("settings.html", symbols=symbols, active_page="settings")
