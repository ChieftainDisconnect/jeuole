# free signals: https://194-242-56-10.sslip.io/m/gh
"""CLI: fetch and cache live payout data (contracts_for, digit payouts, and
rise/fall payouts at multiple durations) for one or more symbols. Run this
after scripts/fetch_historical.py and before scripts/run_batch.py - the
pricing_mispricing and direction_regime families can't be evaluated without
a cached payout snapshot for their symbol.

Usage:
  python scripts/fetch_payouts.py --symbols R_10,R_25,R_75
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings  # noqa: E402
from deriv import historical, payouts, precision  # noqa: E402
from deriv.client import DerivClient  # noqa: E402
from research.engine.context import HIGHER_LOWER_DURATIONS, RISE_FALL_DURATIONS  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True, help="comma-separated symbol codes")
    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    settings = get_settings()

    async with DerivClient(settings) as client:
        for symbol in symbols:
            print(f"Fetching payouts for {symbol}...")
            cf = await payouts.fetch_and_cache_contracts_for(client, symbol)
            available = cf.get("available", [])
            contract_types = {c.get("contract_type") for c in available}
            print(f"  contracts_for: {len(available)} configs, types={sorted(contract_types)}")

            dp = await payouts.fetch_and_cache_digit_payouts(client, symbol)
            print(f"  digit payouts: DIGITOVER={len(dp.get('DIGITOVER', {}))}, DIGITUNDER={len(dp.get('DIGITUNDER', {}))}")

            for duration, unit in RISE_FALL_DURATIONS:
                rf = await payouts.fetch_and_cache_rise_fall_payouts(client, symbol, duration=duration, duration_unit=unit)
                print(f"  rise/fall {duration}{unit}: CALL={rf.get('CALL')}, PUT={rf.get('PUT')}")

            if "HIGHER" in contract_types:
                ticks = historical.load_cache(symbol, "ticks")
                pip_decimals = precision.detect_decimals(ticks["price"]) if ticks is not None and not ticks.empty else None
                if pip_decimals is None:
                    print("  higher/lower: skipped (no cached ticks yet to detect pip precision - run fetch_historical.py first)")
                else:
                    for duration, unit in HIGHER_LOWER_DURATIONS:
                        hl = await payouts.fetch_and_cache_higher_lower_payouts(
                            client, symbol, pip_decimals=pip_decimals, duration=duration, duration_unit=unit
                        )
                        print(f"  higher/lower {duration}{unit} (pip_decimals={pip_decimals}): HIGHER={hl.get('HIGHER')}, LOWER={hl.get('LOWER')}")


if __name__ == "__main__":
    asyncio.run(main())
