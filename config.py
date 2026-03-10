"""Configuration settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_STORE_DIR = BASE_DIR / "data_store"
DATA_STORE_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Settings:
    # API keys
    anthropic_api_key: str = field(default_factory=lambda: os.environ["ANTHROPIC_API_KEY"])
    alpaca_api_key: str = field(default_factory=lambda: os.environ["ALPACA_API_KEY"])
    alpaca_secret_key: str = field(default_factory=lambda: os.environ["ALPACA_SECRET_KEY"])
    alpaca_base_url: str = field(
        default_factory=lambda: os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    )
    fmp_api_key: str = field(default_factory=lambda: os.getenv("FMP_API_KEY", ""))

    # Claude model
    claude_model: str = field(
        default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250929")
    )

    # Risk parameters
    max_position_pct: float = field(
        default_factory=lambda: float(os.getenv("MAX_POSITION_PCT", "0.10"))
    )
    max_portfolio_risk: float = field(
        default_factory=lambda: float(os.getenv("MAX_PORTFOLIO_RISK", "0.20"))
    )

    # Paths
    db_path: Path = field(default_factory=lambda: DATA_STORE_DIR / "hedge_fund.db")

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


def get_settings() -> Settings:
    """Return a Settings instance. Call once at startup."""
    return Settings()
