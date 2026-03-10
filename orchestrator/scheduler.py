"""APScheduler wrapper for daily pipeline runs."""

from __future__ import annotations

import logging
import signal
import sys
from typing import Any

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config import Settings
from orchestrator.pipeline import HedgeFundPipeline

logger = logging.getLogger(__name__)


class PipelineScheduler:
    """Schedules daily pipeline runs using APScheduler."""

    def __init__(self, settings: Settings, symbols: list[str]) -> None:
        self._settings = settings
        self._symbols = symbols
        self._scheduler = BlockingScheduler()
        self._pipeline = HedgeFundPipeline(settings)

    def schedule(self, run_time: str = "09:35") -> None:
        """Schedule daily run at the given time (HH:MM, US/Eastern).

        Args:
            run_time: Time string like "09:35" (24-hour format, Eastern Time).
        """
        hour, minute = run_time.split(":")

        self._scheduler.add_job(
            self._run_pipeline,
            trigger=CronTrigger(
                hour=int(hour),
                minute=int(minute),
                timezone="US/Eastern",
            ),
            id="daily_pipeline",
            name="Daily Hedge Fund Pipeline",
            misfire_grace_time=300,
        )

        # Graceful shutdown
        def shutdown_handler(signum: int, frame: Any) -> None:
            logger.info("Received shutdown signal, stopping scheduler...")
            self._scheduler.shutdown(wait=False)
            sys.exit(0)

        signal.signal(signal.SIGINT, shutdown_handler)
        signal.signal(signal.SIGTERM, shutdown_handler)

        logger.info("Scheduler started. Pipeline will run daily at %s ET for %s", run_time, self._symbols)
        self._scheduler.start()

    def _run_pipeline(self) -> None:
        """Execute the pipeline (called by scheduler)."""
        try:
            results = self._pipeline.run(self._symbols)
            logger.info("Scheduled run complete. Results: %s", results)
        except Exception as exc:
            logger.error("Scheduled pipeline run failed: %s", exc, exc_info=True)
