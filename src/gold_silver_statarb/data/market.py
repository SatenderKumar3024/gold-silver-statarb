"""Validated USD-per-troy-ounce quotes and strictly backward alignment."""

import csv
import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

SYMBOLS = ("XAUUSD", "XAGUSD")
SCENARIOS = (
    "independent",
    "correlated",
    "cointegrated",
    "dynamic",
    "break",
    "volatility",
    "asynchronous",
    "wide_spread",
)


@dataclass(frozen=True, slots=True)
class Quote:
    timestamp: datetime
    symbol: str
    mid: float
    spread_bps: float = 2.0

    def __post_init__(self) -> None:
        if self.timestamp.utcoffset() is None:
            raise ValueError("timezone-aware timestamps required")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(UTC))
        if self.symbol not in SYMBOLS:
            raise ValueError("unsupported instrument")
        if not math.isfinite(self.mid) or self.mid <= 0:
            raise ValueError("price must be finite and positive")
        if not math.isfinite(self.spread_bps) or not 0 <= self.spread_bps < 20_000:
            raise ValueError("invalid full bid-ask spread")


@dataclass(frozen=True, slots=True)
class Pair:
    timestamp: datetime
    gold: Quote
    silver: Quote
    eligible: bool


def validate(quotes: list[Quote]) -> dict[str, list[Quote]]:
    """Reject duplicate instrument timestamps; accept and sort unordered input."""
    grouped: dict[str, list[Quote]] = {symbol: [] for symbol in SYMBOLS}
    seen: set[tuple[str, datetime]] = set()
    for quote in quotes:
        key = (quote.symbol, quote.timestamp)
        if key in seen:
            raise ValueError("duplicate instrument timestamp")
        seen.add(key)
        grouped[quote.symbol].append(quote)
    for rows in grouped.values():
        rows.sort(key=lambda row: row.timestamp)
        if not rows:
            raise ValueError("both instruments required")
    return grouped


def synchronize(quotes: list[Quote], max_age: timedelta) -> list[Pair]:
    """Union-clock as-of join. Pre-pair events are omitted; stale pairs flagged."""
    if max_age < timedelta(0):
        raise ValueError("negative maximum age")
    grouped = validate(quotes)
    gold, silver = grouped["XAUUSD"], grouped["XAGUSD"]
    gt = [row.timestamp for row in gold]
    st = [row.timestamp for row in silver]
    result = []
    for timestamp in sorted(set(gt + st)):
        gi = bisect_right(gt, timestamp) - 1
        si = bisect_right(st, timestamp) - 1
        if gi < 0 or si < 0:
            continue
        g, s = gold[gi], silver[si]
        eligible = timestamp - g.timestamp <= max_age and timestamp - s.timestamp <= max_age
        result.append(Pair(timestamp, g, s, eligible))
    return result


def load_csv(path: Path) -> list[Quote]:
    """Read explicit timestamp,symbol,mid,spread_bps columns; no provider calls."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"timestamp", "symbol", "mid", "spread_bps"} <= set(reader.fieldnames or []):
            raise ValueError("missing quote columns")
        rows = [
            Quote(
                datetime.fromisoformat(row["timestamp"]),
                row["symbol"],
                float(row["mid"]),
                float(row["spread_bps"]),
            )
            for row in reader
        ]
    validate(rows)
    return rows


def synthetic_quotes(n: int, seed: int, scenario: str = "cointegrated") -> list[Quote]:
    """Eight controlled scenarios, on a synthetic daily UTC calendar."""
    if scenario not in SCENARIOS or not 20 <= n <= 100_000:
        raise ValueError("invalid scenario or sample length")
    rng = random.Random(seed)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    x, y, residual = 0.0, 0.0, 0.0
    result = []
    for i in range(n):
        vol = 0.035 if scenario == "volatility" and (i // 80) % 2 else 0.01
        shock = rng.gauss(0, vol)
        x += shock
        if scenario == "independent":
            y += rng.gauss(0, vol)
        elif scenario == "correlated":
            y += 0.8 * shock + rng.gauss(0, vol * 0.6)
        elif scenario == "break" and i >= n // 2:
            y += rng.gauss(0, vol)
        else:
            residual = 0.8 * residual + rng.gauss(0, vol / 2)
            beta = 0.9 + 0.15 * math.sin(i / 80) if scenario == "dynamic" else 0.9
            y = beta * x + residual
        timestamp = start + timedelta(days=i)
        spread = 20.0 if scenario == "wide_spread" else 2.0
        result.append(Quote(timestamp, "XAUUSD", 1800.0 * math.exp(y), spread))
        if scenario != "asynchronous" or i % 13:
            delay = timedelta(hours=2) if scenario == "asynchronous" else timedelta(0)
            result.append(Quote(timestamp + delay, "XAGUSD", 24.0 * math.exp(x), spread))
    return result
