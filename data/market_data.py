"""Alpaca market data client for bars and quotes."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

from config import Settings

logger = logging.getLogger(__name__)


class MarketDataClient:
    """Fetches historical bars and latest quotes from Alpaca."""

    def __init__(self, settings: Settings) -> None:
        self._client = StockHistoricalDataClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
        )

    def get_daily_bars(self, symbol: str, days: int = 90) -> pd.DataFrame:
        """Fetch daily OHLCV bars for the given symbol.

        Returns a DataFrame with columns: open, high, low, close, volume, vwap.
        """
        end = datetime.now()
        start = end - timedelta(days=days)

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
        )
        bars = self._client.get_stock_bars(request)
        df = bars.df
        if isinstance(df.index, pd.MultiIndex):
            df = df.loc[symbol]
        logger.info("Fetched %d daily bars for %s", len(df), symbol)
        return df

    def get_latest_quote(self, symbol: str) -> dict[str, Any]:
        """Fetch the latest quote (bid/ask) for a symbol."""
        request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        quotes = self._client.get_stock_latest_quote(request)
        quote = quotes[symbol]
        return {
            "bid_price": float(quote.bid_price),
            "ask_price": float(quote.ask_price),
            "bid_size": quote.bid_size,
            "ask_size": quote.ask_size,
            "mid_price": (float(quote.bid_price) + float(quote.ask_price)) / 2,
        }

    def get_latest_price(self, symbol: str) -> float:
        """Return the mid-price for a symbol."""
        quote = self.get_latest_quote(symbol)
        return quote["mid_price"]
