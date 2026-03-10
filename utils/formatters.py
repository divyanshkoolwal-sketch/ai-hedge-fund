"""Text truncation and number formatting helpers."""

from __future__ import annotations


def truncate_text(text: str, max_chars: int = 80_000) -> str:
    """Truncate text to fit within Claude's context, preserving beginning and end."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n... [TRUNCATED] ...\n\n" + text[-half:]


def format_currency(value: float) -> str:
    """Format a number as USD currency."""
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.2f}K"
    return f"${value:,.2f}"


def format_pct(value: float, decimals: int = 2) -> str:
    """Format a decimal as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def safe_float(value, default: float = 0.0) -> float:
    """Safely convert a value to float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
