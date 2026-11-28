# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""CLI: run the next batch of hypotheses against cached data, record every
result in the ledger, and print/save a batch report. Works entirely offline
against the local cache - run scripts/fetch_historical.py and
scripts/fetch_payouts.py first.

Usage:
  python scripts/run_batch.py --n 20
  python scripts/run_batch.py --n 20 --symbols R_10,R_25,R_75,BOOM1000,CRASH1000
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FINDINGS_DIR  # noqa: E402
from deriv.symbols import ALL_SYMBOLS  # noqa: E402
from research.engine import context, generator, ledger, ranker, report, runner  # noqa: E402
from research.hypotheses.registry import ensure_registered  # noqa: E402

DEFAULT_SYMBOLS = [s.code for s in ALL_SYMBOLS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="batch size")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS), help="comma-separated symbol codes")
    parser.add_argument("--granularity", type=int, default=60)
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    ensure_registered()

    conn = ledger.connect()
    batch = generator.next_batch(symbols, args.n, conn)
    if not batch:
        print("No untested hypotheses left for this symbol set (or no families registered). Nothing to do.")
        return

    universe = context.load_universe(symbols, granularity=args.granularity)

    results = []
    for family, spec in batch:
        ctx = universe.context_for(spec.symbol)
        result = runner.run_hypothesis(family, spec, ctx)
        ledger.record(conn, result)
        results.append(result)
        n_note = result.holdout.n if result.holdout else (result.out_of_sample.n if result.out_of_sample else (result.in_sample.n if result.in_sample else 0))
        print(f"[{result.verdict:>18}] n={n_note:>7} {spec.symbol:>10} {spec.family}: {spec.description}")

    candidates = ranker.rank_candidates(conn)
    report_md = report.render_batch_report(results, ledger.count(conn), candidates)

    FINDINGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = FINDINGS_DIR / f"batch_report_{stamp}.md"
    report_path.write_text(report_md, encoding="utf-8")

    candidates_path = FINDINGS_DIR / "STRATEGY_CANDIDATES.md"
    candidates_path.write_text(report.render_candidates_doc(candidates), encoding="utf-8")

    print()
    print(report_md)
    print(f"\nSaved: {report_path}")
    print(f"Updated: {candidates_path}")


if __name__ == "__main__":
    main()
