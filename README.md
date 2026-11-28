> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

# deriv-alpha-search

**An automated, statistically rigorous system for searching Deriv synthetic
indices for a real trading edge — and a full, honest account of what it found
across 1,584 tested strategies.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What this is

Deriv's synthetic indices (Volatility, Jump, Boom/Crash, Step, Range Break)
are simulated markets running 24/7 on a disclosed random-walk process. This
project builds a full research pipeline — live API integration, a
statistical validation gauntlet, and an automated hypothesis generator — to
answer one question rigorously: **is there a real, tradeable edge here, on
Rise/Fall, Higher/Lower, or Digit contracts?**

The honest answer, after 1,584 tests across 26 symbols and 7 independent
strategy families: **no.** See [`RESULTS.md`](RESULTS.md) for the complete,
data-backed breakdown.

## Why this repo is worth reading even though the answer is "no"

A trading-bot repo that claims to have found a profitable strategy is a red
flag to anyone technical — real, durable edges in a fair-by-design market
are rare, and claiming one usually means overfitting, not skill. What this
project demonstrates instead:

- **A real two-generation API migration**, solved from raw HTTP traces and a
  schema repo when the official docs were a JS-rendered SPA (see
  [`PROJECT_POSTMORTEM.md`](PROJECT_POSTMORTEM.md)).
- **A statistical pipeline built specifically to prevent self-deception**:
  every hypothesis must clear in-sample significance, out-of-sample
  confirmation, holdout confirmation, and a multiple-testing correction that
  grows with the *entire* history of tests run — not just the current batch.
- **A track record of catching its own false positives before reporting
  them**, live, during development:
  - A hardcoded decimal-precision assumption that fabricated a fake digit
    "edge" from floating-point noise — caught because three different
    hypotheses returned suspiciously identical statistics.
  - A Boom/Crash Accumulator strategy that showed a +61% backtested edge —
    traced to an approximation that didn't match Deriv's real knockout
    barrier, and retired as a documented dead end rather than shipped as a
    finding.
  - An overlapping-window statistical bias, a `pandas` NA-comparison crash,
    and a Martingale-accounting bug — all caught by hand-verified unit tests
    before touching live results.

The full list is in [`RESULTS.md`](RESULTS.md) and
[`PROJECT_POSTMORTEM.md`](PROJECT_POSTMORTEM.md).

## Architecture

```
deriv/                  Deriv "Options API" client
  auth.py                 REST -> OTP -> WebSocket handshake
  client.py                async WebSocket client (ticks_history, contracts_for, proposal)
  historical.py             paginated candle/tick fetch + local parquet cache
  payouts.py                 live payout snapshotting (digits, rise/fall, higher/lower)
  precision.py                per-symbol decimal precision, detected empirically, never assumed
  symbols.py                   registry of synthetic symbols + confirmed contract support

research/
  hypotheses/               one module per strategy family (see RESULTS.md for what each tests)
  stats/                    payout/breakeven math, significance tests, multiple-testing
                            correction, train/OOS/holdout split — all independently unit-tested
  engine/
    ledger.py                 SQLite: every hypothesis ever tried, permanently recorded
    generator.py               proposes the next batch, prioritizes untried specs over retries
    runner.py                   runs a hypothesis through the full validation pipeline
    ranker.py                    ranks anything that reached candidate status
    martingale.py                 Martingale staking simulator against real outcome sequences

scripts/                  CLI entry points (fetch data, fetch payouts, run a batch, diagnose auth)
tests/                    70+ tests, many hand-verified against manually computed expected values
findings/                 the ledger, generated batch reports, and the strategy candidates doc
```

## Methodology

Every hypothesis goes through the same four gates before it can be called a
candidate:

1. **In-sample test** — real quoted payout as the breakeven line (never an
   assumed 50%), z-test / bootstrap CI on the edge, minimum sample size gate.
2. **Out-of-sample confirmation** — re-tested once on a held-out,
   chronologically later slice of data the search never touched.
3. **Holdout confirmation** — a final, single-use slice, touched only by
   hypotheses that already passed both prior stages.
4. **Cumulative multiple-testing correction** — Benjamini-Hochberg applied
   over *every* hypothesis ever recorded in the ledger, so the bar rises
   automatically as the search grows. Testing enough hypotheses will always
   produce something that looks significant by chance; this is what stops
   that from being reported as a discovery.

## Getting started

```bash
python -m venv .venv
.venv/Scripts/activate   # or source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

cp .env.example .env     # fill in DERIV_APP_ID and DERIV_API_TOKEN
                          # token needs "Trade" + "Account management" scopes

python scripts/diagnostic_auth.py           # verify the live connection end to end
python scripts/fetch_historical.py --symbols R_10,R_75 --count 60000
python scripts/fetch_payouts.py --symbols R_10,R_75
python scripts/run_batch.py --n 30 --symbols R_10,R_75
```

Each `run_batch` call proposes the next N untested hypotheses, runs them
against the local data cache, and writes a report to `findings/`.

## Testing

```bash
pytest tests/ -q
```

70+ tests, with a deliberate emphasis on hand-computed expected values
(breakeven math, Benjamini-Hochberg thresholds, Martingale ruin arithmetic)
rather than assertions derived from the same code they're testing.

## What's next

Untested ground, if anyone picks this back up: Touch/No-Touch mispricing
(path-dependent, needs full-path tick simulation), Multiplier-based EV
analysis on Range Break indices (mirroring the Boom/Crash Multiplier check
in `RESEARCH_FINDINGS.md`), and tick-arrival-timing / entropy checks on the
underlying RNG itself.

## License

[MIT](LICENSE)


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
