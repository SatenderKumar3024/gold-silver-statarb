"""Offline paired execution, financial units, costs and auditable accounting."""

import math
from dataclasses import dataclass, field

from gold_silver_statarb.data.market import Pair


@dataclass(frozen=True, slots=True)
class Policy:
    capital: float = 100_000.0
    gross_fraction: float = 0.5
    net_fraction: float = 0.5
    entry: float = 2.0
    exit: float = 0.5
    stop: float = 4.0
    max_hold: int = 20
    delay: int = 1
    slippage_bps: float = 1.0
    commission_bps: float = 0.5
    drawdown_limit: float = 0.15
    gold_step: float = 0.01
    silver_step: float = 0.1
    rebalance_every: int = 5
    max_gold_oz: float = 1000.0
    max_silver_oz: float = 100_000.0

    def __post_init__(self) -> None:
        values = (
            self.capital,
            self.gross_fraction,
            self.net_fraction,
            self.entry,
            self.exit,
            self.stop,
            self.slippage_bps,
            self.commission_bps,
            self.drawdown_limit,
            self.gold_step,
            self.silver_step,
            self.max_gold_oz,
            self.max_silver_oz,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite policy")
        if not (
            self.capital > 0
            and 0 < self.gross_fraction <= 1
            and 0 <= self.net_fraction <= 1
            and 0 <= self.exit < self.entry < self.stop
            and self.max_hold >= 1
            and self.delay >= 1
            and self.slippage_bps >= 0
            and self.commission_bps >= 0
            and 0 < self.drawdown_limit < 1
            and self.gold_step > 0
            and self.silver_step > 0
            and self.rebalance_every >= 1
            and self.max_gold_oz > 0
            and self.max_silver_oz > 0
        ):
            raise ValueError("invalid execution policy")


@dataclass(frozen=True, slots=True)
class Signal:
    z: float | None
    beta: float
    allowed: bool
    size_scale: float = 1.0
    rebalance: bool = False


@dataclass(slots=True)
class Leg:
    quantity: float = 0.0
    basis: float = 0.0
    realized: float = 0.0

    def trade(self, target: float, price: float) -> float:
        delta = target - self.quantity
        if self.quantity * delta < 0:
            closed = min(abs(self.quantity), abs(delta))
            self.realized += closed * math.copysign(1, self.quantity) * (price - self.basis)
        if target == 0:
            self.basis = 0.0
        elif self.quantity * target <= 0:
            self.basis = price
        elif abs(target) > abs(self.quantity):
            self.basis = (abs(self.quantity) * self.basis + abs(delta) * price) / abs(target)
        self.quantity = target
        return delta

    def unrealized(self, price: float) -> float:
        return self.quantity * (price - self.basis)


@dataclass(slots=True)
class Portfolio:
    cash: float
    gold: Leg = field(default_factory=Leg)
    silver: Leg = field(default_factory=Leg)
    costs: float = 0.0

    def equity(self, row: Pair) -> float:
        return self.cash + self.gold.quantity * row.gold.mid + self.silver.quantity * row.silver.mid

    def exposure(self, row: Pair) -> tuple[float, float]:
        g, s = self.gold.quantity * row.gold.mid, self.silver.quantity * row.silver.mid
        return abs(g) + abs(s), g + s


def hedge_quantities(
    direction: int, beta: float, gross: float, row: Pair, policy: Policy
) -> tuple[float, float]:
    """Convert log-price beta to notionals, then round ounces toward zero."""
    if direction not in (-1, 0, 1) or not math.isfinite(beta) or not math.isfinite(gross):
        raise ValueError("invalid hedge inputs")
    if direction == 0:
        return 0.0, 0.0
    if not 0.05 <= beta <= 5.0 or gross <= 0:
        raise ValueError("unstable hedge or nonpositive budget")
    gold_notional = direction * gross / (1 + beta)
    silver_notional = -beta * gold_notional

    def rounded(notional: float, price: float, step: float) -> float:
        return math.copysign(math.floor(abs(notional / price) / step) * step, notional)

    g = rounded(gold_notional, row.gold.mid, policy.gold_step)
    s = rounded(silver_notional, row.silver.mid, policy.silver_step)
    if g == 0 or s == 0:
        raise ValueError("quantity rounding removed a hedge leg")
    if abs(g) > policy.max_gold_oz or abs(s) > policy.max_silver_oz:
        raise ValueError("maximum quantity exceeded")
    return g, s


def fill(book: Portfolio, row: Pair, g: float, s: float, policy: Policy) -> dict[str, float]:
    """Atomic paired fill at mid; half-spread, slippage and commission charged once."""
    if not row.eligible or not all(math.isfinite(v) for v in (g, s)):
        raise ValueError("invalid fill")
    dg, ds = g - book.gold.quantity, s - book.silver.quantity
    gn, sn = abs(dg) * row.gold.mid, abs(ds) * row.silver.mid
    gc = gn * row.gold.spread_bps / 20_000
    sc = sn * row.silver.spread_bps / 20_000
    slip = (gn + sn) * policy.slippage_bps / 10_000
    commission = (gn + sn) * policy.commission_bps / 10_000
    cost = gc + sc + slip + commission
    book.cash -= dg * row.gold.mid + ds * row.silver.mid + cost
    book.gold.trade(g, row.gold.mid)
    book.silver.trade(s, row.silver.mid)
    book.costs += cost
    return {
        "gold_spread": gc,
        "silver_spread": sc,
        "slippage": slip,
        "commission": commission,
        "total": cost,
        "turnover": gn + sn,
    }


def simulate(rows: list[Pair], signals: list[Signal], policy: Policy) -> dict[str, object]:
    """Signals at t; orders no earlier than t+delay; no live execution."""
    if len(rows) != len(signals) or not rows:
        raise ValueError("matched nonempty input required")
    if any(a.timestamp >= b.timestamp for a, b in zip(rows[:-1], rows[1:], strict=True)):
        raise ValueError("strictly increasing pair timestamps required")
    book = Portfolio(policy.capital)
    history: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    pending: tuple[int, int, float, float, str] | None = None
    direction, entered, last_rebalance = 0, 0, 0
    rejected = 0
    peak = policy.capital
    suspended = False
    for i, (row, signal) in enumerate(zip(rows, signals, strict=True)):
        if pending is not None and i >= pending[0]:
            _, target, beta, scale, reason = pending
            if row.eligible:
                try:
                    equity = book.equity(row)
                    if not math.isfinite(scale) or not 0 < scale <= 1:
                        raise ValueError("invalid volatility scale")
                    budget = equity * policy.gross_fraction * 0.99 * scale
                    g, s = hedge_quantities(target, beta, budget, row, policy)
                    net = abs(g * row.gold.mid + s * row.silver.mid)
                    gross = abs(g * row.gold.mid) + abs(s * row.silver.mid)
                    if target and (equity <= 0 or net > equity * policy.net_fraction):
                        raise ValueError("net exposure limit")
                    if target and gross > equity * policy.gross_fraction:
                        raise ValueError("gross exposure limit")
                    costs = fill(book, row, g, s, policy)
                    trades.append(
                        {
                            "timestamp": row.timestamp.isoformat(),
                            "index": i,
                            "direction": target,
                            "reason": reason,
                            "gold_oz": g,
                            "silver_oz": s,
                            **costs,
                        }
                    )
                    if target != direction:
                        entered = i
                    direction, last_rebalance = target, i
                except ValueError:
                    rejected += 1
                pending = None
            elif target != 0:
                # Cancel stale entry; a pending exit waits for a usable pair.
                pending = None
                rejected += 1
        equity = book.equity(row)
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        gross, net = book.exposure(row)
        suspended = suspended or drawdown >= policy.drawdown_limit
        risk_exit = (
            suspended
            or equity <= 0
            or gross > max(equity, 0) * policy.gross_fraction
            or abs(net) > max(equity, 0) * policy.net_fraction
        )
        if pending is None:
            if direction and (
                risk_exit
                or i - entered >= policy.max_hold
                or not signal.allowed
                or (
                    signal.z is not None
                    and (abs(signal.z) <= policy.exit or abs(signal.z) >= policy.stop)
                )
            ):
                pending = (i + policy.delay, 0, 1.0, 1.0, "exit")
            elif (
                direction
                and signal.allowed
                and row.eligible
                and signal.rebalance
                and i - last_rebalance >= policy.rebalance_every
            ):
                pending = (i + policy.delay, direction, signal.beta, signal.size_scale, "rebalance")
            elif (
                not direction
                and not suspended
                and row.eligible
                and signal.allowed
                and signal.z is not None
                and math.isfinite(signal.z)
                and policy.entry <= abs(signal.z) < policy.stop
            ):
                pending = (
                    i + policy.delay,
                    -1 if signal.z > 0 else 1,
                    signal.beta,
                    signal.size_scale,
                    "entry",
                )
        history.append(
            {
                "timestamp": row.timestamp.isoformat(),
                "equity": equity,
                "gross_equity": equity + book.costs,
                "costs": book.costs,
                "drawdown": drawdown,
                "gross_exposure": gross,
                "net_exposure": net,
                "gold_realized_pnl": book.gold.realized,
                "gold_unrealized_pnl": book.gold.unrealized(row.gold.mid),
                "silver_realized_pnl": book.silver.realized,
                "silver_unrealized_pnl": book.silver.unrealized(row.silver.mid),
                "gold_pnl": book.gold.realized + book.gold.unrealized(row.gold.mid),
                "silver_pnl": book.silver.realized + book.silver.unrealized(row.silver.mid),
                "cash": book.cash,
                "gold_oz": book.gold.quantity,
                "silver_oz": book.silver.quantity,
                "eligible": row.eligible,
                "z": signal.z,
            }
        )
    return {
        "history": history,
        "trades": trades,
        "rejected_orders": rejected,
        "open_position": direction != 0,
        "unfilled_order": pending is not None,
        "execution_model": "atomic paired fills; terminal positions marked, not forcibly liquidated",
    }
