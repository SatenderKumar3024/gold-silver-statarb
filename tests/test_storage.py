"""Local data adapter, session and provenance verification."""

from datetime import timedelta

import pytest

from gold_silver_statarb.data.market import synthetic_quotes
from gold_silver_statarb.data.storage import (
    load_quotes,
    provenance,
    session_filter,
    write_parquet,
)


def test_sessions_and_manifest(tmp_path) -> None:
    rows = synthetic_quotes(30, 42)
    start = rows[0].timestamp
    assert len(session_filter(rows, [(start, start + timedelta(days=2))])) == 4
    with pytest.raises(ValueError):
        session_filter(rows, [])
    path = tmp_path / "sample.csv"
    path.write_text(
        "timestamp,symbol,mid,spread_bps\n"
        "2020-01-01T00:00:00+00:00,XAUUSD,1800,2\n"
        "2020-01-01T00:00:00+00:00,XAGUSD,25,2\n"
    )
    assert len(load_quotes(path)) == 2
    first = provenance(path, "synthetic test", "original fixture")
    assert len(first["sha256"]) == 64
    assert first == provenance(path, "synthetic test", "original fixture")
    with pytest.raises(ValueError):
        provenance(path, "", "original fixture")
    with pytest.raises(ValueError):
        load_quotes(tmp_path / "invalid.txt")


def test_optional_parquet_roundtrip(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    rows = synthetic_quotes(30, 42)
    path = tmp_path / "sample.parquet"
    write_parquet(path, rows)
    assert load_quotes(path) == rows
