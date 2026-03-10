"""Risk calculation helpers."""

from __future__ import annotations

import pandas as pd


def compute_volatility(prices: pd.Series, window: int = 20) -> float:
    """Compute annualized volatility from a price series."""
    returns = prices.pct_change().dropna()
    if len(returns) < window:
        return float(returns.std() * (252 ** 0.5)) if len(returns) > 1 else 0.0
    return float(returns.tail(window).std() * (252 ** 0.5))


def compute_max_drawdown(prices: pd.Series) -> float:
    """Compute max drawdown from a price series."""
    if prices.empty:
        return 0.0
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    return float(drawdown.min())


def compute_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """Compute annualized Sharpe ratio."""
    if returns.empty or returns.std() == 0:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf
    return float(excess.mean() / excess.std() * (252 ** 0.5))
