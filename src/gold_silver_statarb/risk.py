"""Research stress scenarios for non-atomic fills and paired exposure."""

import math
from dataclasses import replace
from statistics import pstdev

from gold_silver_statarb.data.market import Pair
from gold_silver_statarb.simulation import Policy, Portfolio, fill, hedge_quantities


def paired_volatility(gold_returns: list[float], silver_returns: list[float], beta: float) -> float:
    """Per-event volatility of a unit-gross log-return hedge approximation."""
    if len(gold_returns) != len(silver_returns) or len(gold_returns) < 3:
        raise ValueError("matched return history required")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("positive finite hedge required")
    values = [
        (g - beta * s) / (1 + beta) for g, s in zip(gold_returns, silver_returns, strict=True)
    ]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite hedge returns")
    return pstdev(values)


def volatility_scale(realized: float, target: float) -> float:
    """Reduce gross risk budget when realized paired volatility exceeds target."""
    if not all(math.isfinite(v) and v >= 0 for v in (realized, target)) or target == 0:
        raise ValueError("invalid volatility budget")
    return min(1.0, target / realized) if realized > 0 else 1.0


def legging_stress(
    rows: list[Pair], beta: float, policy: Policy, delay: int, reject_silver: bool = False
) -> dict[str, object]:
    """Enter gold first, delay silver, or unwind gold after hedge rejection.

    This deliberately non-atomic stress scenario is not the main backtester.
    """
    if delay < 1 or len(rows) <= delay or not rows[0].eligible:
        raise ValueError("insufficient fresh legging scenario")
    book = Portfolio(policy.capital)
    gross_budget = policy.capital * policy.gross_fraction * 0.99
    g, s = hedge_quantities(1, beta, gross_budget, rows[0], policy)
    first = fill(book, rows[0], g, 0.0, policy)
    costs = first["total"]
    initial_equity = book.equity(rows[0])
    peak_net = abs(book.exposure(rows[0])[1])
    completed = False
    outcome = "unresolved"
    events: list[dict[str, object]] = [
        {"index": 0, "action": "gold_filled", "gold_oz": g, "silver_oz": 0.0}
    ]
    for i, row in enumerate(rows[1:], 1):
        peak_net = max(peak_net, abs(book.exposure(row)[1]))
        if i >= delay and row.eligible and not completed:
            if reject_silver:
                cost = fill(book, row, 0.0, 0.0, policy)
                outcome = "hedge_rejected_gold_unwound"
            else:
                cost = fill(book, row, g, s, policy)
                outcome = "hedge_completed"
            costs += cost["total"]
            events.append(
                {
                    "index": i,
                    "action": outcome,
                    "gold_oz": book.gold.quantity,
                    "silver_oz": book.silver.quantity,
                }
            )
            completed = True
    equity = book.equity(rows[-1])
    return {
        "outcome": outcome,
        "events": events,
        "peak_net_notional": peak_net,
        "equity_after_first_leg": initial_equity,
        "terminal_marked_equity": equity,
        "total_costs": costs,
        "unresolved_hedge": not completed,
    }


def shocked_pair(row: Pair, gold_shock: float, silver_shock: float, spread_factor: float) -> Pair:
    """Apply explicit synthetic price and bid-ask shocks to a single quote pair."""
    if (
        not all(math.isfinite(v) for v in (gold_shock, silver_shock, spread_factor))
        or gold_shock <= -1
        or silver_shock <= -1
        or spread_factor < 0
    ):
        raise ValueError("invalid price or spread shock")
    return replace(
        row,
        gold=replace(
            row.gold,
            mid=row.gold.mid * (1 + gold_shock),
            spread_bps=row.gold.spread_bps * spread_factor,
        ),
        silver=replace(
            row.silver,
            mid=row.silver.mid * (1 + silver_shock),
            spread_bps=row.silver.spread_bps * spread_factor,
        ),
    )
