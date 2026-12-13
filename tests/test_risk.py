"""Stress and hedge exposure checks with deterministic synthetic observations."""

from datetime import timedelta

import pytest

from gold_silver_statarb.data.market import synchronize, synthetic_quotes
from gold_silver_statarb.risk import (
    legging_stress,
    paired_volatility,
    shocked_pair,
    volatility_scale,
)
from gold_silver_statarb.simulation import Policy


def test_joint_risk_and_shocks() -> None:
    assert paired_volatility([0.1, -0.1, 0.0], [0.1, -0.1, 0.0], 1) == 0
    assert paired_volatility([0.1, -0.1, 0.0], [0.0, 0.0, 0.0], 1) > 0
    assert volatility_scale(0.02, 0.01) == 0.5
    assert volatility_scale(0.0, 0.01) == 1
    with pytest.raises(ValueError):
        paired_volatility([1], [1], 1)
    with pytest.raises(ValueError):
        paired_volatility([1, 2, 3], [1, 2, 3], -1)
    with pytest.raises(ValueError):
        volatility_scale(1, 0)
    row = synchronize(synthetic_quotes(30, 42), timedelta(0))[0]
    shock = shocked_pair(row, 0.1, -0.05, 3)
    assert shock.gold.mid == pytest.approx(row.gold.mid * 1.1)
    assert shock.silver.mid == pytest.approx(row.silver.mid * 0.95)
    assert shock.gold.spread_bps == row.gold.spread_bps * 3
    with pytest.raises(ValueError):
        shocked_pair(row, -1, 0, 1)


def test_legging_rejection_and_unwind() -> None:
    rows = synchronize(synthetic_quotes(30, 42), timedelta(0))[:5]
    policy = Policy()
    delayed = legging_stress(rows, 1.0, policy, 2)
    rejected = legging_stress(rows, 1.0, policy, 2, True)
    assert delayed["outcome"] == "hedge_completed"
    assert rejected["outcome"] == "hedge_rejected_gold_unwound"
    assert delayed["peak_net_notional"] > 0
    assert rejected["total_costs"] > 0
    assert not rejected["unresolved_hedge"]
    with pytest.raises(ValueError):
        legging_stress(rows, 1, policy, 10)
