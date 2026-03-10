"""Data ingestion client tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from data.earnings_transcripts import EarningsTranscriptClient
from data.news_feed import NewsFeedClient


class TestEarningsTranscriptClient:
    def test_no_api_key(self, settings, db):
        from config import Settings
        no_key_settings = Settings(
            anthropic_api_key="test",
            alpaca_api_key="test",
            alpaca_secret_key="test",
            fmp_api_key="",
            db_path=settings.db_path,
        )
        client = EarningsTranscriptClient(no_key_settings, db)
        result = client.get_latest_transcript("AAPL")
        assert result == []

    def test_cached_transcript(self, settings, db):
        # Pre-populate cache
        db.cache_transcript("AAPL", 2024, 3, "Transcript text", "Summary text")

        client = EarningsTranscriptClient(settings, db)
        cached = db.get_cached_transcript("AAPL", 2024, 3)
        assert cached is not None
        assert cached["transcript_text"] == "Transcript text"


class TestNewsFeedClient:
    @patch("data.news_feed.StockHistoricalDataClient")
    def test_get_recent_news_failure(self, mock_client_cls, settings):
        mock_client = MagicMock()
        mock_client.get_news.side_effect = Exception("API error")
        mock_client_cls.return_value = mock_client

        client = NewsFeedClient(settings)
        client._client = mock_client
        result = client.get_recent_news("AAPL")
        assert result == []
