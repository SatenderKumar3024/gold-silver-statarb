"""Advanced integration checks; test renderer wiring without requiring Plotly."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from gold_silver_statarb import calibration, reporting
from gold_silver_statarb.data.market import synchronize, synthetic_quotes
from gold_silver_statarb.research import main, signal_sets
from gold_silver_statarb.simulation import Policy, Signal, simulate


def test_rebalance_costs_and_quantities() -> None:
    rows = synchronize(synthetic_quotes(30, 42), timedelta(0))[:7]
    first = rows[0]
    rows = [
        replace(
            r,
            gold=replace(r.gold, mid=first.gold.mid),
            silver=replace(r.silver, mid=first.silver.mid),
        )
        for r in rows
    ]
    signals = [Signal(-2.5, 1.0, True, 0.5, True)] * len(rows)
    result = simulate(rows, signals, Policy(rebalance_every=1))
    assert result["trades"][0]["reason"] == "entry"
    assert any(t["reason"] == "rebalance" for t in result["trades"])
    assert all(t["total"] >= 0 for t in result["trades"])
    assert result["history"][1]["gross_exposure"] < 30_000
    invalid = simulate(rows, [Signal(-2.5, 1, True, -1)] * len(rows), Policy())
    assert invalid["rejected_orders"] > 0
    limited = simulate(rows, signals, Policy(max_gold_oz=0.01))
    assert limited["rejected_orders"] > 0


def test_stale_gap_requires_refit() -> None:
    rows = synchronize(synthetic_quotes(300, 42), timedelta(0))
    train = rows[:180]
    test = [*rows[180:182], replace(rows[182], eligible=False), *rows[183:185]]
    signals, details = signal_sets(train, test, True)
    assert all(not s.allowed for s in signals["ratio"][2:])
    assert details["rows"][2]["eligible"] is False
    with pytest.raises(ValueError):
        signal_sets(train, rows[170:180], True)


def test_calibration_retains_failures(monkeypatch) -> None:
    monkeypatch.setattr(calibration, "find_spec", lambda _: None)
    assert calibration.calibration_study()["status"] == "unavailable"
    monkeypatch.setattr(calibration, "find_spec", lambda _: True)
    monkeypatch.setattr(
        calibration,
        "econometrics",
        lambda x, y: {"engle_granger_p": 0.04, "screen_passed": True},
    )
    result = calibration.calibration_study((7, 19))
    assert len(result["trials"]) == 8
    assert result["counts"]["cointegrated"]["nominal_rejections"] == 2

    def unavailable(*args):
        raise ValueError("singular")

    monkeypatch.setattr(calibration, "econometrics", unavailable)
    assert calibration.calibration_study((7,))["counts"]["independent"]["completed"] == 0
    with pytest.raises(ValueError):
        calibration.calibration_study((7, 7))


def test_cli_and_report_wiring(tmp_path, monkeypatch) -> None:
    path = tmp_path / "run"
    assert (
        main(["--observations", "250", "--no-html", "--skip-calibration", "--output", str(path)])
        == 0
    )
    report = json.loads((path / "research.json").read_text())
    assert report["manifest"]["data_kind"] == "synthetic"
    assert len(report["parameter_sensitivity"]) == 3
    assert len(report["legging_stress"]) == 2
    assert report["manifest"]["artifacts"] == ["research.json"]

    class Figure:
        def __init__(self):
            self.panels = set()

        def add_trace(self, trace, row, col):
            self.panels.add((row, col))

        def update_layout(self, **kwargs):
            assert "synthetic" in kwargs["title"]

        def write_html(self, filename, include_plotlyjs):
            assert include_plotlyjs is True
            Path(filename).write_text("renderer wiring test")

    figure = Figure()
    go = SimpleNamespace(Scatter=lambda **kw: kw, Bar=lambda **kw: kw, Heatmap=lambda **kw: kw)
    subplot = SimpleNamespace(make_subplots=lambda **kw: figure)
    monkeypatch.setattr(
        reporting, "import_module", lambda name: go if name.endswith("graph_objects") else subplot
    )
    reporting.write_html(report, path / "wiring.html")
    assert (1, 1) in figure.panels and (10, 2) in figure.panels
    assert len(figure.panels) >= 19
    with pytest.raises(SystemExit):
        main(["--data", str(tmp_path / "sample.csv")])
