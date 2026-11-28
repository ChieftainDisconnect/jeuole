# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""CLI: backfill/refresh the local cache for one or more symbols.

Usage:
  python scripts/fetch_historical.py --symbols R_10,R_25,R_75 --granularity 60 --count 100000
  python scripts/fetch_historical.py --symbols BOOM1000 --style ticks --count 43200
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings  # noqa: E402
from deriv.client import DerivClient  # noqa: E402
from deriv.historical import get_candles, get_ticks  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True, help="comma-separated symbol codes, e.g. R_10,R_25,R_75")
    parser.add_argument("--style", choices=["candles", "ticks"], default="candles")
    parser.add_argument("--granularity", type=int, default=60, help="seconds, candles only")
    parser.add_argument("--count", type=int, default=100_000, help="minimum rows to have cached")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    settings = get_settings()

    async with DerivClient(settings) as client:
        for symbol in symbols:
            print(f"Fetching {symbol} ({args.style})...")
            if args.style == "candles":
                df = await get_candles(
                    client,
                    symbol,
                    granularity=args.granularity,
                    total_count=args.count,
                    force_refresh=args.force_refresh,
                )
            else:
                df = await get_ticks(
                    client,
                    symbol,
                    total_count=args.count,
                    force_refresh=args.force_refresh,
                )
            if df.empty:
                print(f"  {symbol}: got 0 rows.")
                continue
            print(f"  {symbol}: {len(df)} rows cached, epoch range [{df['epoch'].min()}, {df['epoch'].max()}]")
            if len(df) < args.count:
                print(f"  NOTE: requested {args.count} but only {len(df)} available from the API.")


if __name__ == "__main__":
    asyncio.run(main())
