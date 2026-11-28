# Results: 1,584 Strategies Tested, Zero Validated Edges

Final results of the automated strategy-search system in this repository,
run against real Deriv market data across 26 synthetic-index symbols.

## Headline numbers

| | |
|---|---|
| Hypotheses tested | 1,584 |
| Symbols covered | 26 (Volatility incl. 1-second variants, Jump, Bull/Bear, Boom/Crash, Step, Range Break) |
| Hypothesis families | 7 active (1 retired — see below) |
| Validated candidates (survived in-sample + out-of-sample + holdout + correction) | **0** |
| Real bugs caught and fixed via live testing before being reported as findings | 8 |

## Full breakdown by family

| Family | Tested | Cleared any validation gate |
|---|---:|---:|
| Cross-symbol lead-lag | 384 | 0 |
| Regime-conditioned Higher/Lower | 288 | 0 |
| Regime-conditioned direction (Rise/Fall) | 270 | 0 |
| Digit Over/Under mispricing | 270 | 0 |
| Higher/Lower barrier mispricing | 192 | 0 |
| Digit Match/Differ mispricing | 150 | 0 |
| Step Index streak direction | 30 | 0 |
| **Total** | **1,584** | **0** |

Every hypothesis is scored against the *real*, live-quoted payout for its
exact contract (never an assumed 50%), and must clear four gates in order:
in-sample significance (p < 0.05 with a positive bootstrap CI lower bound),
out-of-sample confirmation on a held-out slice, holdout confirmation on data
touched exactly once, and a Benjamini-Hochberg correction recomputed across
*every hypothesis ever tested*, not just the current batch — because testing
enough hypotheses will always produce something that looks significant by
chance alone, and the correction has to grow with the search or that's
exactly what gets reported as a "discovery."

## The closest results — and why none of them count

**Highest win rate found anywhere:** 90.5% (several digit contracts, e.g.
`DIGITDIFF`). All of them lose money — the real breakeven for that contract
is 91.7%. A high win rate on a contract that pays very little for winning is
not the same as an edge; every result here is scored against its own
breakeven, never a round number.

**Largest single edge found:** +4.56 percentage points (JD10, a Jump index,
betting against direction in a high-volatility regime after a 5-candle
streak; p = 0.023, n = 625). This is one result out of 1,584 tried — the
correction bar at that scale is roughly p < 0.00003, nowhere close to 0.023.
It also never reached out-of-sample testing: the qualifying condition was
too rare in the available data for the held-out 30% slice to contain enough
instances to confirm or deny it. The number is real; it was simply never
independently checked, which is the entire point of the pipeline.

## A retired hypothesis family, kept as a documented negative result

`BoomCrashHazardAccumulatorFamily` (in `research/hypotheses/instrument_families.py`)
is intentionally **not registered** in the active pipeline. A live run
produced edges up to +61% on a Boom/Crash Accumulator hazard-timing idea —
which looked like exactly the kind of edge this project was searching for.
It wasn't. The family approximated a contract "breach" using a threshold
that turned out to be nowhere near Deriv's real (much tighter) knockout
barrier, confirmed via a live `proposal` call. The inflated "edge" was the
gap between the approximation and reality, not a market inefficiency — and
it directly contradicted an earlier, correctly-validated finding
(`RESEARCH_FINDINGS.md` §4) that should have been the first red flag.

The real fix isn't available: Deriv's own `ticks_stayed_in` survival data is
a fixed 100-sample array per (symbol, growth rate) that doesn't grow with
more requests — confirmed live, and well under the 500-per-stage minimum
this pipeline requires before rendering any verdict. Kept in the codebase
as a record of what didn't work and why, not as usable code.

## Martingale, run against the real outcome sequences

A separate question from "is there an edge": what happens if Martingale
staking (double the stake after a loss, reset after a win) is layered on
top of the best results this search found, using a $10 account and a $0.40
base stake?

**The account can survive at most 4 consecutive losses** before it cannot
place the next required stake ($0.40 → $0.80 → $1.60 → $3.20 → $6.40, and
only $4.00 remains after four losses). That isn't a tail risk — loss streaks
of 6–15 appeared repeatedly in the real historical data for every strategy
tested.

| Strategy | Win rate | Max loss streak | Wipeouts | Total deposited | Net result |
|---|---:|---:|---:|---:|---:|
| Best raw Rise/Fall edge (never OOS-confirmed) | 52.9% | 7 | 4 | $50.00 | **+$142.28** |
| Best barrier edge (never OOS-confirmed) | 51.2% | 7 | 26 | $270.00 | **−$256.94** |
| Plain unconditional bet, no strategy at all | 50.0% | 10 | 789 | $7,900.00 | **−$7,881.98** |

A wider sweep across all 580 Rise/Fall and Higher/Lower strategies tested on
the Volatility-index family alone: **only 14 (2.4%) ended up net positive**
after accounting for every forced re-deposit. The two "best" results above
came from the same search and looked equally credible on paper — one ended
up profitable, the other lost 95% of what was put in. Martingale does not
create an edge; it only decides whether a strategy with no edge loses slowly
or all at once.

## Bottom line

No real, tradeable edge was found across every angle this project could
construct for Rise/Fall, Higher/Lower, and Digits on Deriv's synthetic
indices — regime-conditioning, streak-conditioning, cross-symbol
correlation, and payout-mispricing, across standard and 1-second Volatility
indices, Jump indices, Bull/Bear indices, Boom/Crash, and Step Index. That's
a complete answer, not an incomplete one: the search was broad, the
statistics were strict on purpose, and three separate fabricated "edges"
were caught and discarded during the process rather than reported as real.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
