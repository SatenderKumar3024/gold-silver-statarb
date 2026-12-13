"""Local file adapters, explicit research-session filters and dataset provenance."""

import hashlib
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from gold_silver_statarb.data.market import Quote, load_csv, validate


def load_quotes(path: Path) -> list[Quote]:
    """Read the canonical quote schema from local CSV or optional Parquet."""
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    if path.suffix.lower() != ".parquet":
        raise ValueError("expected a local CSV or Parquet file")
    pq = import_module("pyarrow.parquet")
    table = pq.read_table(
        path,
        columns=["timestamp", "symbol", "mid", "spread_bps"],
        arrow_extensions_enabled=False,
    )
    result = []
    for row in table.to_pylist():
        timestamp = row["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        if not isinstance(timestamp, datetime):
            raise ValueError("invalid timestamp column")
        result.append(
            Quote(timestamp, str(row["symbol"]), float(row["mid"]), float(row["spread_bps"]))
        )
    validate(result)
    return result


def write_parquet(path: Path, quotes: list[Quote]) -> None:
    """Write explicitly authorized data to a local file; no network transfer."""
    validate(quotes)
    pa = import_module("pyarrow")
    pq = import_module("pyarrow.parquet")
    table = pa.table(
        {
            "timestamp": [q.timestamp for q in quotes],
            "symbol": [q.symbol for q in quotes],
            "mid": [q.mid for q in quotes],
            "spread_bps": [q.spread_bps for q in quotes],
        }
    )
    pq.write_table(table, path)


def session_filter(quotes: list[Quote], intervals: list[tuple[datetime, datetime]]) -> list[Quote]:
    """Apply supplied half-open UTC sessions; never infer broker holidays."""
    if not intervals or any(
        a.utcoffset() is None or b.utcoffset() is None or a >= b for a, b in intervals
    ):
        raise ValueError("invalid explicit session calendar")
    return [
        q
        for q in quotes
        if any(a.astimezone(UTC) <= q.timestamp < b.astimezone(UTC) for a, b in intervals)
    ]


def provenance(path: Path, source: str, permission_reference: str) -> dict[str, object]:
    """Fingerprint bytes without disclosing local paths or credential values."""
    if not source.strip() or not permission_reference.strip():
        raise ValueError("source and data permission reference required")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "source": source,
        "permission_reference": permission_reference,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "format": path.suffix.lower(),
        "units": "USD per troy ounce",
    }
