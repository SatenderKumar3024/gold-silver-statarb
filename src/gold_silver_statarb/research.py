"""Reproducible synthetic experiments with frozen, out-of-sample evaluation."""

import argparse
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict, replace
from datetime import timedelta
from importlib import import_module, metadata
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from gold_silver_statarb.data.market import SCENARIOS, Pair, load_csv, synchronize, synthetic_quotes
from gold_silver_statarb.models import (
    Kalman,
    econometrics,
    log_prices,
    mean_reversion,
    ols,
    trailing_z,
)
from gold_silver_statarb.regime import features, fit_regimes
from gold_silver_statarb.risk import legging_stress, paired_volatility, shocked_pair, volatility_scale
from gold_silver_statarb.simulation import Policy, Signal, simulate
from gold_silver_statarb.validation import (
    block_interval,
    eligible_training,
    partitions,
    performance,
    walk_windows,
)

MODELS = ("cash", "ratio", "static", "rolling", "kalman", "adaptive")


def signal_sets(
    train: list[Pair], test: list[Pair], screened: bool, window: int = 20
) -> tuple[dict[str, list[Signal]], dict[str, object]]:
    """All fitted parameters are training-only; dynamic updates are forward-only."""
    eligible_training(train)
    if window < 3 or window > len(train):
        raise ValueError("invalid trailing window")
    if test and (test[0].timestamp <= train[-1].timestamp or any(
        a.timestamp >= b.timestamp for a, b in zip(test[:-1], test[1:], strict=True)
    )):
        raise ValueError("test observations must follow training chronologically")
    step = train[1].timestamp - train[0].timestamp
    previous_time = train[-1].timestamp
    grid_broken = False
    x, y = log_prices(train)
    static = ols(x, y)
    kalman = Kalman.from_fit(static, mean(x))
    history = [static.residual(a, b) for a, b in zip(x, y, strict=True)]
    ratios = [b - a for a, b in zip(x, y, strict=True)]
    rolling_history: list[float] = []
    returns = [b - a for a, b in zip(y[:-1], y[1:], strict=True)]
    vol_threshold = 2 * pstdev(returns)
    silver_returns = [b - a for a, b in zip(x[:-1], x[1:], strict=True)]
    target_vol = paired_volatility(returns, silver_returns, max(0.05, static.beta))
    regime = None
    prior = None
    center, scale = 0.0, 1.0
    hmm_status = "not fitted"
    try:
        regime, center, scale = fit_regimes(returns)
        prior = regime.filter([(v - center) / scale for v in returns])[-1]
        hmm_status = "trained on training returns only"
    except (ImportError, ValueError, ArithmeticError) as exc:
        hmm_status = type(exc).__name__ + ": HMM unavailable; adaptive uses baseline volatility"
    signals: dict[str, list[Signal]] = {name: [] for name in MODELS}
    details: list[dict[str, object]] = []
    for row in test:
        grid_broken = grid_broken or not row.eligible or row.timestamp - previous_time != step
        previous_time = row.timestamp
        if grid_broken:
            for name in MODELS:
                signals[name].append(Signal(None, 1.0, False))
            details.append({"timestamp": row.timestamp.isoformat(), "eligible": False, "reason": "refit required after stale or irregular grid"})
            continue
        a, b = math.log(row.silver.mid), math.log(row.gold.mid)
        ratio = b - a
        residual = static.residual(a, b)
        rolling = ols(x[-max(window, 50) :], y[-max(window, 50) :])
        rolling_residual = rolling.residual(a, b)
        innovation, variance, beta = kalman.step(a, b)
        zs = trailing_z(residual, history, window)
        zr = trailing_z(ratio, ratios, window)
        zroll = trailing_z(rolling_residual, rolling_history, window)
        zk = innovation / math.sqrt(variance)
        latest_return = b - y[-1]
        recent = [j - i for i, j in zip(y[-window:-1], y[-window + 1 :], strict=True)]
        vol = pstdev([*recent, latest_return])
        stable = abs(rolling.beta - static.beta) <= 0.75 and vol <= vol_threshold
        probability = None
        if regime is not None:
            prior = regime.filter([(latest_return - center) / scale], prior)[0]
            probability = prior[1]
        allowed = screened and 0.05 <= static.beta <= 5
        dynamic_allowed = allowed and 0.05 <= beta <= 5
        silver_recent = [j - i for i, j in zip(x[-window:-1], x[-window + 1 :], strict=True)]
        realized = paired_volatility([*recent, latest_return], [*silver_recent, a - x[-1]], max(0.05, beta))
        size_scale = volatility_scale(realized, max(target_vol, 1e-8))
        signals["cash"].append(Signal(None, 1.0, False))
        signals["ratio"].append(Signal(zr, 1.0, True))
        signals["static"].append(Signal(zs, static.beta, allowed))
        signals["rolling"].append(
            Signal(zroll, rolling.beta, allowed and 0.05 <= rolling.beta <= 5, size_scale, True)
        )
        signals["kalman"].append(Signal(zk, beta, dynamic_allowed, size_scale, True))
        signals["adaptive"].append(
            Signal(
                zk, beta, dynamic_allowed and stable and (probability is None or probability < 0.5),
                size_scale, True,
            )
        )
        details.append(
            {
                "timestamp": row.timestamp.isoformat(),
                "eligible": True,
                "ratio": row.gold.mid / row.silver.mid,
                "static_beta": static.beta,
                "rolling_beta": rolling.beta,
                "kalman_prior_beta": beta,
                "kalman_posterior_beta": kalman.beta,
                "kalman_beta_sd": math.sqrt(kalman.p11),
                "innovation": innovation,
                "innovation_variance": variance,
                "spread": residual,
                "spread_z": zs,
                "innovation_z": zk,
                "stable_regime": stable,
                "paired_volatility": realized,
                "volatility_size_scale": size_scale,
                "high_variance_probability": probability,
            }
        )
        x.append(a)
        y.append(b)
        history.append(residual)
        ratios.append(ratio)
        rolling_history.append(rolling_residual)
    original_x, original_y = log_prices(train)
    residuals = [static.residual(a, b) for a, b in zip(original_x, original_y, strict=True)]
    try:
        reversion = mean_reversion(residuals)
    except ValueError:
        reversion = {"phi": None, "mu": None, "kappa": None, "sigma": None, "half_life": None}
    return signals, {
        "static_hedge": asdict(static),
        "mean_reversion": reversion,
        "hmm_status": hmm_status,
        "hmm_transition": regime.transition if regime is not None else None,
        "volatility_threshold": vol_threshold,
        "rows": details,
    }


def evaluate(train: list[Pair], test: list[Pair], policy: Policy) -> dict[str, Any]:
    """Train once, evaluate fixed parameters; absence of diagnostics means abstention."""
    eligible_training(train)
    x, y = log_prices(train)
    diagnostics: dict[str, object]
    try:
        diagnostics = econometrics(x, y)
    except (ImportError, ValueError, ArithmeticError) as exc:
        diagnostics = {"screen_passed": False, "status": type(exc).__name__}
    signals, models = signal_sets(train, test, diagnostics.get("screen_passed") is True)
    outcomes: dict[str, Any] = {}
    for name, values in signals.items():
        result = simulate(test, values, policy)
        history: Any = result["history"]
        equities = [float(row["equity"]) for row in history]
        metrics = performance(equities, policy.capital)
        returns = [
            b / a - 1
            for a, b in zip([policy.capital, *equities[:-1]], equities, strict=True)
            if a > 0
        ]
        interval = block_interval(returns, min(10, len(returns)), 200) if returns else None
        outcomes[name] = {
            "metrics": metrics,
            "mean_event_return_ci": interval,
            "simulation": result,
        }
    return {"diagnostics": diagnostics, "models": models, "strategies": outcomes}


def clean(value: Any) -> Any:
    """Represent unavailable nonfinite statistics explicitly as JSON null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def experiment(
    rows: list[Pair], policy: Policy, source: str, seed: int, scenario: str
) -> dict[str, Any]:
    """Fixed configuration: development sensitivity and a separately evaluated holdout."""
    start = time.perf_counter()
    train_slice, dev_slice, holdout_slice = partitions(len(rows))
    train, development, holdout = rows[train_slice], rows[dev_slice], rows[holdout_slice]
    dev = evaluate(train, development, policy)
    # No tuning on holdout: freeze policy, refit models on all pre-holdout data.
    final = evaluate(train + development, holdout, policy)
    sensitivity = []
    for multiplier in (0.0, 1.0, 3.0):
        variant = replace(
            policy,
            slippage_bps=policy.slippage_bps * multiplier,
            commission_bps=policy.commission_bps * multiplier,
        )
        result = evaluate(train, development, variant)
        sensitivity.append(
            {
                "cost_multiplier_excluding_spread": multiplier,
                "returns": {
                    name: data["metrics"]["total_return"]
                    for name, data in result["strategies"].items()
                },
            }
        )
    parameter_sensitivity = []
    for entry in (1.5, 2.0, 2.5):
        variant = replace(policy, entry=entry, exit=min(policy.exit, entry / 2), stop=max(policy.stop, entry + 0.5))
        result = evaluate(train, development, variant)
        parameter_sensitivity.append({"entry": entry, "returns": {name: data["metrics"]["total_return"] for name, data in result["strategies"].items()}})
    stress = []
    if len(holdout) > 3 and holdout[0].eligible:
        stress_rows = [holdout[0], *[shocked_pair(r, 0.05, -0.05, 3) for r in holdout[1:4]]]
        for reject in (False, True):
            stress.append(legging_stress(stress_rows, 1.0, policy, 2, reject))
    walk = []
    preholdout = train + development
    for tr, te in walk_windows(len(preholdout), len(train), max(25, len(development) // 2)):
        result = evaluate(preholdout[tr], preholdout[te], policy)
        walk.append(
            {
                "train": [tr.start, tr.stop],
                "test": [te.start, te.stop],
                "returns": {
                    name: data["metrics"]["total_return"]
                    for name, data in result["strategies"].items()
                },
            }
        )
    dataset = [
        [
            r.timestamp.isoformat(),
            r.gold.timestamp.isoformat(),
            r.gold.mid,
            r.gold.spread_bps,
            r.silver.timestamp.isoformat(),
            r.silver.mid,
            r.silver.spread_bps,
            r.eligible,
        ]
        for r in rows
    ]
    config = {"policy": asdict(policy), "seed": seed, "scenario": scenario, "source": source}
    versions = {"python": platform.python_version()}
    for name in ("statsmodels", "numpy", "hmmlearn", "plotly"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    manifest = {
        "data_kind": source,
        "dataset_sha256": fingerprint(dataset),
        "config_sha256": fingerprint(config),
        "config": config,
        "git_commit": os.environ.get("GITHUB_SHA", "not supplied"),
        "instrument_units": "USD per troy ounce; quantities in synthetic ounces",
        "observations": len(rows),
        "splits": {"train": len(train), "development": len(development), "holdout": len(holdout)},
        "attempted_configurations": 7,
        "model_selection": "none; fixed policy; development-only sensitivity",
        "dependencies": versions,
        "runtime_seconds": time.perf_counter() - start,
        "status": "completed",
        "artifacts": ["research.json", "research.html"],
    }
    manifest["experiment_id"] = fingerprint(
        [manifest["dataset_sha256"], manifest["config_sha256"], manifest["git_commit"]]
    )
    report: dict[str, Any] = clean(
        {
            "manifest": manifest,
            "development": dev,
            "holdout": final,
            "cost_sensitivity": sensitivity,
            "parameter_sensitivity": parameter_sensitivity,
            "legging_stress": stress,
            "walk_forward": walk,
            "market_features": features(rows),
            "market": dataset,
        }
    )
    return report


def write_html(report: dict[str, Any], path: Path) -> None:
    """Generate interactive charts from actual experiment records, offline."""
    go = import_module("plotly.graph_objects")
    subplots = import_module("plotly.subplots")
    fig = subplots.make_subplots(
        rows=4,
        cols=2,
        subplot_titles=(
            "Normalized prices",
            "Gold/silver ratio",
            "Hedge coefficients",
            "Spread and innovation",
            "Net equity",
            "Drawdown",
            "Gold and silver P&L (Kalman)",
            "Transaction costs (Kalman)",
        ),
    )
    market = report["market"]
    dates = [r[0] for r in market]
    for name, column in (("Gold", 2), ("Silver", 5)):
        fig.add_trace(
            go.Scatter(x=dates, y=[r[column] / market[0][column] for r in market], name=name),
            row=1,
            col=1,
        )
    fig.add_trace(go.Scatter(x=dates, y=[r[2] / r[5] for r in market], name="Ratio"), row=1, col=2)
    details = report["holdout"]["models"]["rows"]
    for name in ("static_beta", "rolling_beta", "kalman_prior_beta"):
        fig.add_trace(
            go.Scatter(
                x=[r["timestamp"] for r in details], y=[r.get(name) for r in details], name=name
            ),
            row=2,
            col=1,
        )
    for name in ("spread_z", "innovation_z"):
        fig.add_trace(
            go.Scatter(
                x=[r["timestamp"] for r in details], y=[r.get(name) for r in details], name=name
            ),
            row=2,
            col=2,
        )
    for name, outcome in report["holdout"]["strategies"].items():
        history = outcome["simulation"]["history"]
        t = [r["timestamp"] for r in history]
        fig.add_trace(go.Scatter(x=t, y=[r["equity"] for r in history], name=name), row=3, col=1)
        fig.add_trace(
            go.Scatter(x=t, y=[r["drawdown"] for r in history], name=name + " DD"), row=3, col=2
        )
    history = report["holdout"]["strategies"]["kalman"]["simulation"]["history"]
    for name in ("gold_pnl", "silver_pnl", "costs"):
        fig.add_trace(
            go.Scatter(
                x=[r["timestamp"] for r in history], y=[r[name] for r in history], name=name
            ),
            row=4,
            col=2 if name == "costs" else 1,
        )
    fig.update_layout(
        height=1400, title="Gold-silver research — " + report["manifest"]["data_kind"]
    )
    fig.write_html(str(path), include_plotlyjs=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", type=int, default=600)
    parser.add_argument("--scenario", choices=SCENARIOS, default="cointegrated")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("research-output"))
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args(argv)
    quotes = (
        load_csv(args.csv)
        if args.csv
        else synthetic_quotes(args.observations, args.seed, args.scenario)
    )
    rows = synchronize(quotes, timedelta(0))
    report = experiment(
        rows, Policy(), "user-supplied" if args.csv else "synthetic", args.seed, args.scenario
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.no_html:
        report["manifest"]["artifacts"] = ["research.json"]
    (args.output / "research.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    if not args.no_html:
        write_html(report, args.output / "research.html")
    print(
        json.dumps(
            {
                "manifest": report["manifest"],
                "holdout_metrics": {
                    name: data["metrics"] for name, data in report["holdout"]["strategies"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
