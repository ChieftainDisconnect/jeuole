"""Cumulative, corrected significance + ranking over the whole ledger.

Runs after every batch. Recomputes Benjamini-Hochberg over ALL in-sample, ALL
out-of-sample, and ALL holdout p-values ever recorded (not just this batch) -
a hypothesis's status can change as more tests accumulate, which is the
intended, honest behavior (research/stats/multiple_testing.py). Only a
hypothesis that survives correction at every one of the three stages, on top
of already having cleared the runner's raw provisional-pass gates, counts as
a real candidate.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from research.engine import ledger
from research.stats.multiple_testing import benjamini_hochberg

FDR = 0.05


@dataclass
class RankedCandidate:
    signature: str
    family: str
    symbol: str
    contract_type: str
    description: str
    params_json: str
    is_edge: float
    oos_edge: float
    ho_edge: float
    is_n: int
    oos_n: int
    ho_n: int
    is_p: float
    oos_p: float
    ho_p: float
    ho_ci_lower: float


def _corrected_pass_signatures(conn: sqlite3.Connection, stage: str) -> set[str]:
    pairs = ledger.p_values_for_stage(conn, stage)
    if not pairs:
        return set()
    signatures, p_values = zip(*pairs)
    passed = benjamini_hochberg(list(p_values), fdr=FDR)
    return {sig for sig, ok in zip(signatures, passed) if ok}


def rank_candidates(conn: sqlite3.Connection) -> list[RankedCandidate]:
    is_pass = _corrected_pass_signatures(conn, "is")
    oos_pass = _corrected_pass_signatures(conn, "oos")
    ho_pass = _corrected_pass_signatures(conn, "ho")

    candidates: list[RankedCandidate] = []
    for row in ledger.fetch_all(conn):
        if row["verdict"] != "provisional_pass":
            continue
        sig = row["signature"]
        if sig not in is_pass or sig not in oos_pass or sig not in ho_pass:
            continue
        if row["ho_ci_lower"] is None or row["ho_ci_lower"] <= 0:
            continue
        candidates.append(
            RankedCandidate(
                signature=sig,
                family=row["family"],
                symbol=row["symbol"],
                contract_type=row["contract_type"],
                description=row["description"],
                params_json=row["params_json"],
                is_edge=row["is_edge"],
                oos_edge=row["oos_edge"],
                ho_edge=row["ho_edge"],
                is_n=row["is_n"],
                oos_n=row["oos_n"],
                ho_n=row["ho_n"],
                is_p=row["is_p_value"],
                oos_p=row["oos_p_value"],
                ho_p=row["ho_p_value"],
                ho_ci_lower=row["ho_ci_lower"],
            )
        )

    # Rank by the most conservative evidence first: the holdout edge's bootstrap CI lower
    # bound (holdout is the least-tuned-on data), then by raw holdout edge as a tiebreaker.
    candidates.sort(key=lambda c: (c.ho_ci_lower, c.ho_edge), reverse=True)
    return candidates
