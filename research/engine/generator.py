# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Proposes the next batch of hypothesis instances to test, round-robining
across registered families and skipping anything already in the ledger
(signature-deduped) so re-running a batch never re-tests the same thing.
"""

from __future__ import annotations

import sqlite3
from collections import deque

from research.engine import ledger
from research.hypotheses.base import HypothesisFamily, HypothesisSpec

FAMILIES: dict[str, HypothesisFamily] = {}


def register(family: HypothesisFamily) -> None:
    FAMILIES[family.name] = family


def next_batch(symbols: list[str], batch_size: int, conn: sqlite3.Connection) -> list[tuple[HypothesisFamily, HypothesisSpec]]:
    tested = ledger.tested_signatures(conn)
    retryable = ledger.insufficient_data_signatures(conn)
    queues: deque[tuple[HypothesisFamily, deque[HypothesisSpec]]] = deque()
    for name in sorted(FAMILIES):
        family = FAMILIES[name]
        fresh: list[HypothesisSpec] = []
        retry: list[HypothesisSpec] = []
        for spec in family.generate(symbols):
            sig = spec.signature()
            if sig in tested:
                continue
            (retry if sig in retryable else fresh).append(spec)
        # never-attempted specs first - a spec stuck on insufficient_data (e.g. a hazard
        # bucket too rare in the available tick history) would otherwise re-occupy the
        # same early queue slot every batch and crowd out the family's unexplored space.
        specs = deque(fresh + retry)
        if specs:
            queues.append((family, specs))

    batch: list[tuple[HypothesisFamily, HypothesisSpec]] = []
    while queues and len(batch) < batch_size:
        family, specs = queues.popleft()
        batch.append((family, specs.popleft()))
        if specs:
            queues.append((family, specs))
    return batch
