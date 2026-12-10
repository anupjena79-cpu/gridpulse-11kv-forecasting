"""Entry point for the GridPulse 11kV Demand Forecasting & Procurement Dashboard."""

import argparse
import os
from backend.server import run_server


def main() -> None:
    default_host = os.environ.get("HOST", "0.0.0.0")
    default_port = int(os.environ.get("PORT", "8765"))

    parser = argparse.ArgumentParser(description="GridPulse 11kV 15-Min Demand Forecasting Server")
    parser.add_argument("--host", default=default_host, help="Bind host (default: HOST env or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=default_port, help="Bind port (default: PORT env or 8765)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
