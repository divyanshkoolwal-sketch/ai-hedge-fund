#!/usr/bin/env python3
"""Entry point for the hedge fund dashboard.

Usage:
    python run_dashboard.py              # localhost:5000
    python run_dashboard.py --port 8080  # custom port
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dashboard.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Hedge Fund Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    app = create_app()
    print(f"\n  AI Hedge Fund Dashboard")
    print(f"  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
