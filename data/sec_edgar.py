"""SEC EDGAR filings client using edgartools."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from config import Settings
from storage.database import Database

logger = logging.getLogger(__name__)


class SECEdgarClient:
    """Fetches and caches SEC filings (10-K, 10-Q, 8-K) via edgartools."""

    FILING_TYPES = ["10-K", "10-Q", "8-K"]

    def __init__(self, settings: Settings, db: Database) -> None:
        self._db = db
        # edgartools requires setting identity for EDGAR fair access
        try:
            from edgar import set_identity
            set_identity("HedgeFundBot bot@example.com")
        except Exception:
            logger.warning("Could not set EDGAR identity")

    def get_filings(self, symbol: str, filing_types: list[str] | None = None, count: int = 3) -> list[dict[str, Any]]:
        """Fetch recent filings for a symbol.

        Returns list of dicts with keys: filing_type, filing_date, content, content_hash.
        """
        filing_types = filing_types or self.FILING_TYPES
        results = []

        for ft in filing_types:
            try:
                filings = self._fetch_filings(symbol, ft, count)
                results.extend(filings)
            except Exception as exc:
                logger.warning("Failed to fetch %s filings for %s: %s", ft, symbol, exc)

        logger.info("Retrieved %d filings for %s", len(results), symbol)
        return results

    def _fetch_filings(self, symbol: str, filing_type: str, count: int) -> list[dict[str, Any]]:
        """Fetch filings of a specific type from EDGAR."""
        from edgar import Company

        company = Company(symbol)
        filings = company.get_filings(form=filing_type).latest(count)
        results = []

        for filing in filings:
            filing_date = str(filing.filing_date)
            content_hash = hashlib.sha256(f"{symbol}:{filing_type}:{filing_date}".encode()).hexdigest()[:16]

            # Check cache
            cached = self._db.get_cached_filing(symbol, filing_type)
            if cached and cached["content_hash"] == content_hash and cached["summary"]:
                results.append({
                    "filing_type": filing_type,
                    "filing_date": filing_date,
                    "content": cached["summary"],
                    "content_hash": content_hash,
                    "cached": True,
                })
                continue

            # Fetch full text
            try:
                text = filing.text()[:100_000]  # Limit to 100K chars
            except Exception:
                text = f"[Filing {filing_type} dated {filing_date} - text extraction failed]"

            results.append({
                "filing_type": filing_type,
                "filing_date": filing_date,
                "content": text,
                "content_hash": content_hash,
                "cached": False,
            })

        return results

    def cache_summary(self, symbol: str, filing_type: str, filing_date: str, content_hash: str, summary: str) -> None:
        """Store a filing summary in the cache."""
        self._db.cache_filing(symbol, filing_type, filing_date, content_hash, summary)
