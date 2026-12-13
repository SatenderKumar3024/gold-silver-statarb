"""Chronological research evaluation and dependent-data uncertainty."""

import math
import random
from statistics import mean, stdev

from gold_silver_statarb.data.market import Pair


def partitions(n: int) -> tuple[slice, slice, slice]:
    """Fixed 60/20/20 split; holdout never used in selection."""
    if n < 250:
        raise ValueError("at least 250 synchronized observations required")
    a, b = n * 3 // 5, n * 4 // 5
    return slice(0, a), slice(a, b), slice(b, n)


def walk_windows(n: int, training: int, testing: int) -> list[tuple[slice, slice]]:
    """Rolling train/test slices, disjoint test windows, no future fit."""
    if training < 50 or testing < 1 or n < training + testing:
        raise ValueError("invalid walk-forward lengths")
    return [
        (slice(end - training, end), slice(end, min(end + testing, n)))
        for end in range(training, n, testing)
    ]


def block_interval(
    values: list[float], block: int, replicates: int = 500, seed: int = 42
) -> tuple[float, float]:
    """Circular block bootstrap interval for the mean of dependent returns."""
    n = len(values)
    if not 1 <= block <= n or replicates < 100:
        raise ValueError("invalid bootstrap configuration")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite bootstrap input")
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample: list[float] = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(values[(start + j) % n] for j in range(block))
        draws.append(mean(sample[:n]))
    draws.sort()
    return draws[int(0.025 * (replicates - 1))], draws[int(0.975 * (replicates - 1))]


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values in original order."""
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in pvalues):
        raise ValueError("invalid p-value")
    result = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        result[i] = running
    return result


def performance(equities: list[float], capital: float) -> dict[str, float | None]:
    """Equity metrics; no annualization of irregular or unspecified frequencies."""
    if capital <= 0 or not equities or not all(math.isfinite(v) for v in equities):
        raise ValueError("invalid equity history")
    previous = [capital, *equities[:-1]]
    returns = [b / a - 1 for a, b in zip(previous, equities, strict=True) if a > 0]
    peak, drawdown = capital, 0.0
    for value in equities:
        peak = max(peak, value)
        drawdown = max(drawdown, 1 - value / peak)
    volatility = stdev(returns) if len(returns) > 1 else 0.0
    return {
        "total_return": equities[-1] / capital - 1,
        "max_drawdown": drawdown,
        "per_event_volatility": volatility,
        "unannualized_sharpe_zero_rf": mean(returns) / volatility if volatility > 0 else None,
    }


def eligible_training(rows: list[Pair]) -> None:
    """Do not silently fit models across stale gaps or irregular intervals."""
    if len(rows) < 50 or not all(r.eligible for r in rows):
        raise ValueError("training requires at least 50 fresh matched observations")
    intervals = {b.timestamp - a.timestamp for a, b in zip(rows[:-1], rows[1:], strict=True)}
    if len(intervals) != 1 or next(iter(intervals)).total_seconds() <= 0:
        raise ValueError("econometric training requires a regular chronological grid")
