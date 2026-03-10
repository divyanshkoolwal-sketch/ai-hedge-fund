"""Pipeline service - background pipeline execution + auto-scheduler."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

# In-memory state for the running pipeline
_pipeline_state: dict[str, Any] = {
    "running": False,
    "progress": 0,
    "status": "idle",
    "symbols": [],
    "current_symbol": "",
    "results": None,
    "error": None,
}
_lock = threading.Lock()

# Scheduler state
_scheduler_state: dict[str, Any] = {
    "enabled": False,
    "interval_minutes": 60,
    "symbols": [],
    "last_run": None,
    "next_run": None,
    "total_runs": 0,
}
_scheduler_lock = threading.Lock()
_scheduler_thread: threading.Thread | None = None
_scheduler_stop = threading.Event()


def get_pipeline_state() -> dict[str, Any]:
    """Return current pipeline state."""
    with _lock:
        return dict(_pipeline_state)


def start_pipeline(settings, symbols: list[str]) -> bool:
    """Start the pipeline in a background thread. Returns False if already running."""
    with _lock:
        if _pipeline_state["running"]:
            return False
        _pipeline_state["running"] = True
        _pipeline_state["progress"] = 0
        _pipeline_state["status"] = "starting"
        _pipeline_state["symbols"] = symbols
        _pipeline_state["current_symbol"] = ""
        _pipeline_state["results"] = None
        _pipeline_state["error"] = None

    thread = threading.Thread(
        target=_run_pipeline,
        args=(settings, symbols),
        daemon=True,
    )
    thread.start()
    return True


def _run_pipeline(settings, symbols: list[str]) -> None:
    """Execute the pipeline in a background thread."""
    try:
        from orchestrator.pipeline import HedgeFundPipeline

        pipeline = HedgeFundPipeline(settings)

        with _lock:
            _pipeline_state["status"] = "running"
            _pipeline_state["progress"] = 10

        # We run the full pipeline - progress is estimated
        total = len(symbols)
        results = {}

        # Run the pipeline (it processes all symbols internally)
        all_results = pipeline.run(symbols)

        # Map results
        for i, sym in enumerate(symbols):
            with _lock:
                _pipeline_state["current_symbol"] = sym
                _pipeline_state["progress"] = 10 + int(80 * (i + 1) / total)
            results[sym] = all_results.get(sym, {"error": "No result"})

        with _lock:
            _pipeline_state["progress"] = 100
            _pipeline_state["status"] = "complete"
            _pipeline_state["results"] = results
            _pipeline_state["running"] = False

    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        with _lock:
            _pipeline_state["status"] = "error"
            _pipeline_state["error"] = str(exc)
            _pipeline_state["running"] = False


# --- Auto-scheduler ----------------------------------------------------------

def get_scheduler_state() -> dict[str, Any]:
    """Return current scheduler state."""
    with _scheduler_lock:
        return dict(_scheduler_state)


def start_scheduler(settings, symbols: list[str], interval_minutes: int = 60) -> bool:
    """Start the auto-scheduler. Returns False if already running."""
    global _scheduler_thread

    with _scheduler_lock:
        if _scheduler_state["enabled"]:
            return False
        _scheduler_state["enabled"] = True
        _scheduler_state["interval_minutes"] = interval_minutes
        _scheduler_state["symbols"] = symbols

    _scheduler_stop.clear()
    _scheduler_thread = threading.Thread(
        target=_scheduler_loop,
        args=(settings, symbols, interval_minutes),
        daemon=True,
    )
    _scheduler_thread.start()
    logger.info("Auto-scheduler started: %s every %d min", symbols, interval_minutes)
    return True


def stop_scheduler() -> bool:
    """Stop the auto-scheduler. Returns False if not running."""
    with _scheduler_lock:
        if not _scheduler_state["enabled"]:
            return False
        _scheduler_state["enabled"] = False
        _scheduler_state["next_run"] = None

    _scheduler_stop.set()
    logger.info("Auto-scheduler stopped")
    return True


def _scheduler_loop(settings, symbols: list[str], interval_minutes: int) -> None:
    """Background loop that triggers pipeline runs on an interval."""
    while not _scheduler_stop.is_set():
        # Compute next run time
        now = datetime.now()
        with _scheduler_lock:
            _scheduler_state["next_run"] = now.strftime("%Y-%m-%d %H:%M:%S")

        # Wait for pipeline to be free, then run
        _wait_for_idle()

        if _scheduler_stop.is_set():
            break

        logger.info("Auto-scheduler triggering pipeline for %s", symbols)
        started = start_pipeline(settings, symbols)

        if started:
            with _scheduler_lock:
                _scheduler_state["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                _scheduler_state["total_runs"] += 1

            # Wait for pipeline to complete before scheduling next
            _wait_for_complete()

        if _scheduler_stop.is_set():
            break

        # Sleep for the interval (check stop event every 5s)
        remaining = interval_minutes * 60
        with _scheduler_lock:
            next_time = datetime.now().timestamp() + remaining
            _scheduler_state["next_run"] = datetime.fromtimestamp(next_time).strftime("%Y-%m-%d %H:%M:%S")

        while remaining > 0 and not _scheduler_stop.is_set():
            time.sleep(min(5, remaining))
            remaining -= 5


def _wait_for_idle() -> None:
    """Block until the pipeline is no longer running."""
    while True:
        if _scheduler_stop.is_set():
            return
        with _lock:
            if not _pipeline_state["running"]:
                return
        time.sleep(2)


def _wait_for_complete() -> None:
    """Block until the current pipeline run finishes."""
    while True:
        if _scheduler_stop.is_set():
            return
        with _lock:
            if not _pipeline_state["running"]:
                return
        time.sleep(2)
