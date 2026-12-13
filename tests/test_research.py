"""Numerical reference, causal execution and end-to-end research regression tests."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from gold_silver_statarb.data.market import (
    SCENARIOS,
    Quote,
    load_csv,
    synchronize,
    synthetic_quotes,
)
from gold_silver_statarb.models import Hedge, Kalman, econometrics, mean_reversion, ols, trailing_z
from gold_silver_statarb.regime import GaussianRegime, features
from gold_silver_statarb.research import clean, experiment, fingerprint, signal_sets
from gold_silver_statarb.simulation import (
    Leg,
    Policy,
    Portfolio,
    Signal,
    fill,
    hedge_quantities,
    simulate,
)
from gold_silver_statarb.validation import (
    block_interval,
    eligible_training,
    holm,
    partitions,
    performance,
    walk_windows,
)


def pairs(n: int = 300, seed: int = 42) -> list:
    return synchronize(synthetic_quotes(n, seed), timedelta(0))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_synthetic_scenarios(scenario: str) -> None:
    rows = synthetic_quotes(80, 4, scenario)
    assert rows == synthetic_quotes(80, 4, scenario)
    assert all(row.mid > 0 for row in rows)
    assert rows != synthetic_quotes(80, 5, scenario)


def test_validation_and_alignment(tmp_path) -> None:
    timestamp = datetime(2020, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        Quote(timestamp.replace(tzinfo=None), "XAUUSD", 10)
    with pytest.raises(ValueError):
        Quote(timestamp, "UNKNOWN", 10)
    with pytest.raises(ValueError):
        Quote(timestamp, "XAUUSD", math.nan)
    with pytest.raises(ValueError):
        Quote(timestamp, "XAUUSD", 10, -1)
    g = Quote(timestamp, "XAUUSD", 1800)
    s = Quote(timestamp + timedelta(hours=1), "XAGUSD", 25)
    g2 = replace(g, timestamp=timestamp + timedelta(hours=2))
    with pytest.raises(ValueError):
        synchronize([g, g, s], timedelta(hours=1))
    with pytest.raises(ValueError):
        synchronize([g], timedelta(hours=1))
    with pytest.raises(ValueError):
        synchronize([g, s], timedelta(seconds=-1))
    rows = synchronize([g2, s, g], timedelta(0))
    assert len(rows) == 2 and not any(r.eligible for r in rows)
    assert rows[0].gold == g
    assert rows[0].silver == s
    assert synchronize([g2, s, g], timedelta(hours=1))[0].eligible
    assert all(r.gold.timestamp <= r.timestamp and r.silver.timestamp <= r.timestamp for r in rows)
    path = tmp_path / "quotes.csv"
    path.write_text(
        "timestamp,symbol,mid,spread_bps\n2020-01-01T00:00:00+00:00,XAUUSD,1800,2\n2020-01-01T00:00:00+00:00,XAGUSD,25,2\n"
    )
    assert len(load_csv(path)) == 2
    path.write_text("price\n1\n")
    with pytest.raises(ValueError):
        load_csv(path)
    with pytest.raises(ValueError):
        synthetic_quotes(10, 1)


def test_models_and_mean_reversion() -> None:
    fit = ols([1, 2, 3, 4], [5, 8, 11, 14])
    assert fit == Hedge(2.0, 3.0)
    assert fit.residual(5, 17) == 0
    with pytest.raises(ValueError):
        ols([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        ols([1], [1])
    assert trailing_z(3.0, [0, 1, 2], 3) == pytest.approx(math.sqrt(6))
    assert trailing_z(3, [1, 1, 1], 3) is None
    assert trailing_z(3, [1], 3) is None
    with pytest.raises(ValueError):
        trailing_z(1, [1], 1)
    series = [0.0]
    for _ in range(30):
        series.append(1 + 0.8 * series[-1])
    estimate = mean_reversion(series)
    assert estimate["phi"] == pytest.approx(0.8)
    assert estimate["half_life"] == pytest.approx(-math.log(2) / math.log(0.8))
    assert mean_reversion([1, 2, 4, 8, 16])["half_life"] is None
    with pytest.raises(ValueError):
        mean_reversion(series, 0)


def test_kalman_prior_and_covariance() -> None:
    k = Kalman.from_fit(Hedge(2, 3), 1)
    error, variance, beta = k.step(1, 6)
    assert error == pytest.approx(1)
    assert beta == 3
    assert variance == pytest.approx(0.010026)
    for i in range(100):
        k.step(1 + i / 100, 5 + 3 * i / 100)
        assert k.p00 * k.p11 - k.p01**2 >= -1e-14
    with pytest.raises(ValueError):
        k.step(math.nan, 1)
    k.r = 0
    with pytest.raises(ValueError):
        k.step(1, 1)


def test_regime_and_features() -> None:
    model = GaussianRegime((0, 0), (1, 4), ((0.95, 0.05), (0.05, 0.95)), (0.5, 0.5))
    values = [0.1, -0.1, 0.4, 5.0]
    probs = model.filter(values)
    assert probs[:3] == model.filter(values[:3])
    assert all(sum(p) == pytest.approx(1) for p in probs)
    assert probs[-1][1] > probs[0][1]
    with pytest.raises(ValueError):
        model.filter([math.nan])
    rows = pairs(80)
    f = features(rows)
    assert f[0]["gold_log_return"] is None
    assert f[-1]["correlation"] is not None
    assert f[:40] == features(rows[:40])
    assert features([rows[0], replace(rows[1], eligible=False)])[1]["gold_log_return"] is None
    with pytest.raises(ValueError):
        features(rows, 1)


def test_ledger_and_costs() -> None:
    row = pairs(30)[0]
    policy = Policy()
    book = Portfolio(100_000)
    g, s = hedge_quantities(1, 0.9, 50_000, row, policy)
    assert g > 0 and s < 0
    costs = fill(book, row, g, s, policy)
    assert book.equity(row) == pytest.approx(100_000 - costs["total"])
    exit_cost = fill(book, row, 0, 0, policy)
    assert exit_cost["total"] == pytest.approx(costs["total"])
    assert book.cash == pytest.approx(100_000 - 2 * costs["total"])
    assert book.exposure(row) == (0, 0)
    leg = Leg()
    leg.trade(2, 10)
    leg.trade(3, 13)
    leg.trade(1, 14)
    assert leg.realized == pytest.approx(6)
    leg.trade(-1, 12)
    assert leg.realized == pytest.approx(7)
    assert leg.unrealized(10) == pytest.approx(2)
    with pytest.raises(ValueError):
        hedge_quantities(1, -1, 50_000, row, policy)
    with pytest.raises(ValueError):
        hedge_quantities(1, 1, 0.01, row, policy)
    with pytest.raises(ValueError):
        hedge_quantities(2, 1, 50_000, row, policy)
    with pytest.raises(ValueError):
        fill(book, replace(row, eligible=False), g, s, policy)
    with pytest.raises(ValueError):
        Policy(delay=0)


def test_simulation_causal_and_reconciles() -> None:
    rows = pairs(30)[:5]
    signals = [
        Signal(-2.5, 1, True),
        Signal(-2.5, 1, True),
        Signal(0, 1, True),
        Signal(0, 1, True),
        Signal(None, 1, False),
    ]
    result = simulate(rows, signals, Policy())
    trades = result["trades"]
    assert [t["index"] for t in trades] == [1, 3]
    assert not result["open_position"]
    for item in result["history"]:
        assert item["equity"] == pytest.approx(
            100_000 + item["gold_pnl"] + item["silver_pnl"] - item["costs"]
        )
    stale = simulate([rows[0], replace(rows[1], eligible=False), *rows[2:]], signals, Policy())
    assert stale["rejected_orders"] == 1
    rejected = simulate(rows, [Signal(-3, -1, True)] * len(rows), Policy())
    assert rejected["rejected_orders"] > 0
    with pytest.raises(ValueError):
        simulate(rows, [], Policy())
    with pytest.raises(ValueError):
        simulate(rows[::-1], signals, Policy())


def test_validation_metrics() -> None:
    tr, dv, ho = partitions(300)
    assert (tr.stop, dv.start, dv.stop, ho.start, ho.stop) == (180, 180, 240, 240, 300)
    assert all(a.stop == b.start for a, b in walk_windows(300, 100, 50))
    assert holm([0.01, 0.04, 0.02]) == pytest.approx([0.03, 0.04, 0.04])
    assert block_interval([2.0] * 20, 4) == (2.0, 2.0)
    assert performance([110, 99, 105], 100)["max_drawdown"] == pytest.approx(0.1)
    for call in (
        lambda: partitions(20),
        lambda: walk_windows(20, 10, 2),
        lambda: holm([-0.1]),
        lambda: block_interval([1], 2),
        lambda: performance([], 100),
        lambda: eligible_training(pairs(30)),
    ):
        with pytest.raises(ValueError):
            call()


def test_pipeline_and_future_perturbation() -> None:
    rows = pairs()
    train, test = rows[:180], rows[180:200]
    first, _ = signal_sets(train, test, True)
    second, _ = signal_sets(train, test + rows[200:220], True)
    assert all(first[name] == second[name][: len(test)] for name in first)
    report = experiment(rows, Policy(), "synthetic", 42, "cointegrated")
    assert report["manifest"]["splits"] == {"train": 180, "development": 60, "holdout": 60}
    assert report["holdout"]["strategies"]["cash"]["metrics"]["total_return"] == 0
    assert len(report["cost_sensitivity"]) == 3
    assert report["manifest"]["dataset_sha256"] == fingerprint(report["market"])
    assert clean(math.inf) is None


def test_optional_econometrics_reference() -> None:
    pytest.importorskip("statsmodels")
    np = pytest.importorskip("numpy")
    from statsmodels.tsa.stattools import coint

    rows = pairs(600)
    x = [math.log(r.silver.mid) for r in rows]
    y = [math.log(r.gold.mid) for r in rows]
    result = econometrics(x, y)
    assert result["engle_granger_p"] == pytest.approx(coint(np.array(y), np.array(x))[1])
    assert 0 <= result["engle_granger_p"] <= 1
