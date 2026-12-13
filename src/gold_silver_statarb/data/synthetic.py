"""Deterministic synthetic USD-per-ounce observations, not market history."""

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

Scenario = Literal["cointegrated", "independent"]


@dataclass(frozen=True, slots=True)
class Observation:
    timestamp: str
    gold: float
    silver: float


def generate_pair(n: int, seed: int, scenario: Scenario) -> list[Observation]:
    """Generate daily synthetic observations using log-price random walks."""
    if not 2 <= n <= 100_000:
        raise ValueError("observations must be between 2 and 100000")
    if scenario not in ("cointegrated", "independent"):
        raise ValueError("unknown synthetic scenario")
    rng = random.Random(seed)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    silver_log = math.log(24.0)
    gold_log = math.log(1800.0)
    residual = 0.0
    observations = []
    for i in range(n):
        silver_log += rng.gauss(0.0, 0.01)
        if scenario == "cointegrated":
            residual = 0.8 * residual + rng.gauss(0.0, 0.005)
            gold_log = math.log(1800.0) + 0.9 * (silver_log - math.log(24.0)) + residual
        else:
            gold_log += rng.gauss(0.0, 0.01)
        observations.append(
            Observation(
                timestamp=(start + timedelta(days=i)).isoformat(),
                gold=math.exp(gold_log),
                silver=math.exp(silver_log),
            )
        )
    return observations
