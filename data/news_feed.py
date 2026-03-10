"""Alpaca news API client."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

from config import Settings

logger = logging.getLogger(__name__)


class NewsFeedClient:
    """Fetches recent news articles for a symbol via Alpaca."""

    def __init__(self, settings: Settings) -> None:
        self._client = NewsClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
        )

    def get_recent_news(self, symbol: str, days: int = 7, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch recent news articles for a symbol.

        Returns list of dicts with keys: headline, summary, source, url, created_at.
        """
        end = datetime.now()
        start = end - timedelta(days=days)

        try:
            request = NewsRequest(
                symbols=symbol,
                start=start,
                end=end,
                limit=limit,
            )
            news_set = self._client.get_news(request)
            raw_articles = news_set.dict().get("news", [])

            articles = []
            for article in raw_articles:
                articles.append({
                    "headline": article.get("headline", ""),
                    "summary": article.get("summary", "") or "",
                    "source": article.get("source", ""),
                    "url": str(article.get("url", "")),
                    "created_at": str(article.get("created_at", "")),
                })

            logger.info("Fetched %d news articles for %s", len(articles), symbol)
            return articles
        except Exception as exc:
            logger.warning("Failed to fetch news for %s: %s", symbol, exc)
            return []
