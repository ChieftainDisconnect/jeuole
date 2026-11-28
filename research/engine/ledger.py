# free signals: https://194-242-56-10.sslip.io/m/gh
"""Persistent, append-only record of every hypothesis instance ever tested -
pass or fail. This is the source of truth the cumulative multiple-testing
correction (research/stats/multiple_testing.py, applied in ranker.py) reads
from - a run that only looked at the current batch's p-values would silently
defeat the whole point of correcting for how many hypotheses have been tried
(PROJECT_POSTMORTEM.md Checklist B #2).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from config import LEDGER_PATH
from research.engine.runner import RunResult, StageResult

_STAGE_COLUMNS = ["n", "win_rate", "breakeven", "edge", "z", "p_value", "ci_lower", "ci_upper", "extra_json"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hypothesis_tests (
    signature TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    symbol TEXT NOT NULL,
    contract_type TEXT NOT NULL,
    params_json TEXT NOT NULL,
    description TEXT NOT NULL,
    verdict TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    is_n INTEGER, is_win_rate REAL, is_breakeven REAL, is_edge REAL, is_z REAL, is_p_value REAL,
    is_ci_lower REAL, is_ci_upper REAL, is_extra_json TEXT,
    oos_n INTEGER, oos_win_rate REAL, oos_breakeven REAL, oos_edge REAL, oos_z REAL, oos_p_value REAL,
    oos_ci_lower REAL, oos_ci_upper REAL, oos_extra_json TEXT,
    ho_n INTEGER, ho_win_rate REAL, ho_breakeven REAL, ho_edge REAL, ho_z REAL, ho_p_value REAL,
    ho_ci_lower REAL, ho_ci_upper REAL, ho_extra_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_hypothesis_tests_family ON hypothesis_tests(family);
CREATE INDEX IF NOT EXISTS idx_hypothesis_tests_verdict ON hypothesis_tests(verdict);
"""


def connect(path=LEDGER_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def tested_signatures(conn: sqlite3.Connection) -> set[str]:
    """Signatures the generator should skip re-proposing entirely. Deliberately
    excludes 'insufficient_data' verdicts - those mean the cache didn't have
    enough data yet, not that the hypothesis was actually evaluated, so they
    must stay retryable once scripts/fetch_historical.py / fetch_payouts.py
    catch up. See insufficient_data_signatures() for how retries are prioritized.
    """
    rows = conn.execute("SELECT signature FROM hypothesis_tests WHERE verdict != 'insufficient_data'")
    return {row["signature"] for row in rows}


def insufficient_data_signatures(conn: sqlite3.Connection) -> set[str]:
    """Signatures that came back 'insufficient_data' at least once. The generator
    uses this to deprioritize retries behind never-attempted specs - without this,
    a spec that's deterministically starved of data (e.g. a rare hazard bucket with
    only a day of tick history) gets re-proposed in the same early queue slot every
    batch forever, crowding out that family's unexplored parameter space.
    """
    rows = conn.execute("SELECT signature FROM hypothesis_tests WHERE verdict = 'insufficient_data'")
    return {row["signature"] for row in rows}


def _stage_values(stage: StageResult | None) -> list:
    if stage is None:
        return [None] * len(_STAGE_COLUMNS)
    return [stage.n, stage.win_rate, stage.breakeven, stage.edge, stage.z, stage.p_value, stage.ci_lower, stage.ci_upper, json.dumps(stage.extra)]


def record(conn: sqlite3.Connection, result: RunResult) -> None:
    now = datetime.now(timezone.utc).isoformat()
    signature = result.spec.signature()
    existing = conn.execute("SELECT created_at FROM hypothesis_tests WHERE signature = ?", (signature,)).fetchone()
    created_at = existing["created_at"] if existing else now

    columns = ["signature", "family", "symbol", "contract_type", "params_json", "description", "verdict", "created_at", "updated_at"]
    values: list = [
        signature,
        result.spec.family,
        result.spec.symbol,
        result.spec.contract_type,
        json.dumps(result.spec.params),
        result.spec.description,
        result.verdict,
        created_at,
        now,
    ]
    for prefix, stage in (("is", result.in_sample), ("oos", result.out_of_sample), ("ho", result.holdout)):
        columns.extend(f"{prefix}_{col}" for col in _STAGE_COLUMNS)
        values.extend(_stage_values(stage))

    placeholders = ", ".join("?" for _ in columns)
    conn.execute(
        f"INSERT OR REPLACE INTO hypothesis_tests ({', '.join(columns)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()


def fetch_all(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM hypothesis_tests").fetchall()


def p_values_for_stage(conn: sqlite3.Connection, stage: str) -> list[tuple[str, float]]:
    """stage in {'is', 'oos', 'ho'}. Returns (signature, p_value) for rows where that stage was actually evaluated."""
    rows = conn.execute(f"SELECT signature, {stage}_p_value AS p FROM hypothesis_tests WHERE {stage}_p_value IS NOT NULL")
    return [(row["signature"], row["p"]) for row in rows]


def count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) AS c FROM hypothesis_tests").fetchone()["c"]
