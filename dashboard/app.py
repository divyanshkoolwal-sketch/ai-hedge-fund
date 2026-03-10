"""Flask application factory for the hedge fund dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask

# Ensure project root is on sys.path so we can import config, storage, etc.
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config import get_settings
from storage.database import Database


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )

    settings = get_settings()
    app.config["settings"] = settings

    # Shared database instance (kept open for the app lifetime)
    db = Database(settings)
    db.connect()
    app.config["db"] = db

    # --- Jinja filters -----------------------------------------------------------
    @app.template_filter("currency")
    def currency_filter(value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return "$0.00"
        if abs(v) >= 1_000_000:
            return f"${v / 1_000_000:,.2f}M"
        if abs(v) >= 1_000:
            return f"${v / 1_000:,.2f}K"
        return f"${v:,.2f}"

    @app.template_filter("pct")
    def pct_filter(value, decimals=2):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return "0.00%"
        return f"{v * 100:.{decimals}f}%"

    @app.template_filter("signal_color")
    def signal_color_filter(signal):
        colors = {
            "BULLISH": "#00d4aa",
            "BEARISH": "#ff4757",
            "NEUTRAL": "#ffa502",
        }
        return colors.get(str(signal).upper(), "#ffa502")

    # --- Register blueprints -----------------------------------------------------
    from dashboard.routes.views import views_bp
    from dashboard.routes.api import api_bp

    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp, url_prefix="/api")

    @app.teardown_appcontext
    def close_db(exception):
        pass  # DB kept alive; closed on process exit

    return app
