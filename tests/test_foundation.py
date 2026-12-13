"""Foundation acceptance and deterministic-data tests."""

import json
import math
from datetime import datetime

import pytest

from gold_silver_statarb.cli import main
from gold_silver_statarb.data.synthetic import generate_pair


def test_reproducibility() -> None:
    rows = generate_pair(50, 42, "cointegrated")
    assert rows == generate_pair(50, 42, "cointegrated")
    assert rows != generate_pair(50, 43, "cointegrated")
    assert rows != generate_pair(50, 42, "independent")
    assert all(math.isfinite(r.gold) and r.gold > 0 for r in rows)
    assert all(math.isfinite(r.silver) and r.silver > 0 for r in rows)
    times = [datetime.fromisoformat(r.timestamp) for r in rows]
    assert all(t.utcoffset() is not None for t in times)
    assert times == sorted(set(times))


def test_invalid_count() -> None:
    with pytest.raises(ValueError):
        generate_pair(1, 42, "cointegrated")


def test_cli_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--observations", "10", "--seed", "7"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["data_kind"] == "synthetic"
    assert first["observations"] == 10
    assert len(first["dataset_sha256"]) == 64
    assert main(["demo", "--observations", "10", "--seed", "7"]) == 0
    assert json.loads(capsys.readouterr().out) == first


def test_cli_invalid_count() -> None:
    with pytest.raises(SystemExit) as error:
        main(["demo", "--observations", "1"])
    assert error.value.code == 2
