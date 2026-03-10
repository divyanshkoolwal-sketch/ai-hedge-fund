"""CLI entry point for the AI-native hedge fund."""

from __future__ import annotations

import argparse
import sys

from config import get_settings
from orchestrator.pipeline import HedgeFundPipeline
from orchestrator.scheduler import PipelineScheduler
from utils.logging_config import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Native Hedge Fund - Autonomous trading via agent swarms",
    )
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        default="paper",
        help="Trading mode (default: paper)",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="AAPL,MSFT,GOOGL,NVDA,AMZN",
        help="Comma-separated list of symbols to analyze",
    )
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run the pipeline once and exit",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default=None,
        help="Schedule daily run at this time (HH:MM ET), e.g. '09:35'",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger("main")

    if args.mode == "live":
        logger.error("Live trading is not supported. Use --mode paper.")
        sys.exit(1)

    symbols = [s.strip().upper() for s in args.symbols.split(",")]
    logger.info("Mode: %s | Symbols: %s", args.mode, symbols)

    if args.run_once:
        pipeline = HedgeFundPipeline(settings)
        results = pipeline.run(symbols)
        logger.info("Pipeline results:")
        for sym, result in results.items():
            logger.info("  %s: %s", sym, result)
    elif args.schedule:
        scheduler = PipelineScheduler(settings, symbols)
        scheduler.schedule(args.schedule)
    else:
        logger.error("Specify --run-once or --schedule <HH:MM>")
        sys.exit(1)


if __name__ == "__main__":
    main()
