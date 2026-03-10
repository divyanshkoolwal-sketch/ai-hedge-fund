"""Financial Modeling Prep earnings transcript client."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import requests

from config import Settings
from storage.database import Database

logger = logging.getLogger(__name__)

FMP_BASE_URL = "https://financialmodelingprep.com/api/v3"


class EarningsTranscriptClient:
    """Fetches earnings call transcripts from Financial Modeling Prep."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self._api_key = settings.fmp_api_key
        self._db = db

    def get_latest_transcript(self, symbol: str, count: int = 2) -> list[dict[str, Any]]:
        """Fetch the most recent earnings transcripts for a symbol.

        Returns list of dicts with keys: year, quarter, transcript, cached.
        """
        if not self._api_key:
            logger.warning("FMP_API_KEY not set, skipping earnings transcripts")
            return []

        now = datetime.now()
        year = now.year
        quarter = (now.month - 1) // 3 + 1

        results = []
        attempts = 0

        while len(results) < count and attempts < 8:
            attempts += 1
            transcript = self._fetch_one(symbol, year, quarter)
            if transcript:
                results.append(transcript)

            # Move to previous quarter
            quarter -= 1
            if quarter == 0:
                quarter = 4
                year -= 1

        logger.info("Retrieved %d transcripts for %s", len(results), symbol)
        return results

    def _fetch_one(self, symbol: str, year: int, quarter: int) -> dict[str, Any] | None:
        """Fetch a single transcript, using cache when available."""
        cached = self._db.get_cached_transcript(symbol, year, quarter)
        if cached and cached["transcript_text"]:
            return {
                "year": year,
                "quarter": quarter,
                "transcript": cached["transcript_text"],
                "summary": cached["summary"],
                "cached": True,
            }

        try:
            url = f"{FMP_BASE_URL}/earning_call_transcript/{symbol}"
            params = {"year": year, "quarter": quarter, "apikey": self._api_key}
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            if not data:
                return None

            transcript_text = data[0].get("content", "") if isinstance(data, list) else data.get("content", "")
            if not transcript_text:
                return None

            # Truncate very long transcripts
            transcript_text = transcript_text[:80_000]

            # Cache the raw transcript
            self._db.cache_transcript(symbol, year, quarter, transcript_text, "")

            return {
                "year": year,
                "quarter": quarter,
                "transcript": transcript_text,
                "summary": None,
                "cached": False,
            }
        except Exception as exc:
            logger.warning("Failed to fetch transcript for %s Q%d %d: %s", symbol, quarter, year, exc)
            return None

    def cache_summary(self, symbol: str, year: int, quarter: int, summary: str) -> None:
        """Update the cached transcript with its summary."""
        self._db.execute(
            """UPDATE earnings_transcripts SET summary = ? WHERE symbol = ? AND fiscal_year = ? AND fiscal_quarter = ?""",
            (summary, symbol, year, quarter),
        )
        self._db.commit()
