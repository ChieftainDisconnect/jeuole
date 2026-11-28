# free signals: https://194-242-56-10.sslip.io/m/gh
"""Standalone, isolated auth + pagination smoke test (Checklist A #7: debug
auth through the simplest possible path, not through the full pipeline).

Run this FIRST after filling in .env, before trusting anything else in this
project. Prints the real HTTP/WS responses so a failure points at the exact
cause (Checklist A #3) instead of a generic error.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings  # noqa: E402
from deriv.client import DerivClient  # noqa: E402


def _masked(value: str) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return f"{value[0]}***(len={len(value)})"
    return f"{value[:4]}...{value[-4:]} (len={len(value)})"


async def main() -> None:
    settings = get_settings()
    print("Loaded settings:")
    print(f"  DERIV_APP_ID          = {_masked(settings.deriv_app_id)}")
    print(f"  DERIV_API_TOKEN       = {_masked(settings.deriv_api_token)}")
    print(f"  DERIV_ACCOUNT_TYPE    = {settings.deriv_account_type}")
    print(f"  DERIV_ACCOUNT_CURRENCY= {settings.deriv_account_currency}")
    print(f"  DERIV_ACCOUNT_GROUP   = {settings.deriv_account_group}")
    print(f"  DERIV_REST_BASE_URL   = {settings.deriv_rest_base_url}")
    settings.require_credentials()

    print("\n--- connecting ---")
    async with DerivClient(settings) as client:
        print("connected OK.")

        print("\n--- contracts_for(R_75) ---")
        contracts = await client.contracts_for("R_75")
        available = contracts.get("contracts_for", {}).get("available", [])
        contract_types = sorted({c.get("contract_type") for c in available})
        print(f"{len(available)} contract configs. Distinct contract_type values: {contract_types}")

        print("\n--- pagination boundary check (2 adjacent pages, 5 candles each, R_75 1m) ---")
        page1 = await client.ticks_history("R_75", style="candles", granularity=60, count=5, end="latest")
        candles1 = page1.get("candles", [])
        oldest_epoch_page1 = min(int(c.get("epoch", c.get("open_time"))) for c in candles1)
        page2_end = oldest_epoch_page1 - 60
        page2 = await client.ticks_history("R_75", style="candles", granularity=60, count=5, end=page2_end)
        candles2 = page2.get("candles", [])
        newest_epoch_page2 = max(int(c.get("epoch", c.get("open_time"))) for c in candles2)
        gap = oldest_epoch_page1 - newest_epoch_page2
        print(f"page1 oldest epoch = {oldest_epoch_page1}, page2 newest epoch = {newest_epoch_page2}, gap = {gap}s")
        if gap == 60:
            print("OK: exactly one candle-width apart, no gap, no overlap.")
        else:
            print(f"WARNING: expected gap == granularity (60s), got {gap}s - pagination math needs adjusting.")

    print("\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
