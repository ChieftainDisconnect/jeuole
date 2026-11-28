"""Shared interface every hypothesis-family module implements.

A "hypothesis instance" (`HypothesisSpec`) is one concrete, fully-parameterized
bet: a family + symbol + contract type + parameter set. `HypothesisFamily`
enumerates instances and, given a data window, turns each into a win/loss
outcome array scored against a real breakeven - the runner (research/engine/runner.py)
owns the generic in-sample -> out-of-sample -> holdout pipeline on top of that,
identically for every family, so no family can quietly skip a validation stage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import pandas as pd

from research.engine.context import MarketContext


@dataclass(frozen=True)
class HypothesisSpec:
    family: str
    symbol: str
    contract_type: str
    params: dict[str, Any]
    description: str

    def signature(self) -> str:
        payload = json.dumps(
            {"family": self.family, "symbol": self.symbol, "contract_type": self.contract_type, "params": self.params},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class EvaluationInput:
    outcomes: np.ndarray  # 1.0 = win, 0.0 = loss, one entry per fired signal
    breakeven: float
    extra: dict[str, Any] = field(default_factory=dict)


class HypothesisFamily:
    name: str

    def generate(self, symbols: list[str]) -> Iterator[HypothesisSpec]:
        raise NotImplementedError

    def data_for_split(self, spec: HypothesisSpec, context: MarketContext) -> pd.DataFrame | None:
        """The full chronological DataFrame the runner should carve into in-sample/OOS/holdout windows."""
        raise NotImplementedError

    def evaluate(self, spec: HypothesisSpec, window: pd.DataFrame, context: MarketContext) -> EvaluationInput | None:
        """Return None if this window has no fireable signals (e.g. too short, or missing data)."""
        raise NotImplementedError


def slice_by_epoch_range(df: pd.DataFrame, epoch_min: int, epoch_max: int) -> pd.DataFrame:
    mask = (df["epoch"] >= epoch_min) & (df["epoch"] <= epoch_max)
    return df.loc[mask].reset_index(drop=True)
