"""Twenty experiment-backed interactive research panels, with no remote assets."""

from importlib import import_module
from pathlib import Path
from typing import Any


def write_html(report: dict[str, Any], path: Path) -> None:
    go = import_module("plotly.graph_objects")
    subplots = import_module("plotly.subplots")
    titles = (
        "Normalized synthetic prices",
        "Gold/silver price ratio",
        "Trailing Pearson return correlation",
        "Training-test p-values (different nulls)",
        "Static and dynamic hedge ratios",
        "One-step-ahead innovations",
        "Posterior hedge uncertainty",
        "Static log-price residual",
        "Spread and innovation Z-scores",
        "Training half-life (events)",
        "Forward regime probabilities",
        "HMM transition matrix",
        "Kalman order events",
        "Gross versus net equity",
        "Drawdown comparison",
        "Leg-level P&L",
        "Transaction cost components",
        "Gross and net notional exposure",
        "Development parameter sensitivity",
        "Walk-forward net returns",
    )
    fig = subplots.make_subplots(rows=10, cols=2, subplot_titles=titles, vertical_spacing=0.035)

    def line(panel: int, x: list[Any], y: list[Any], name: str) -> None:
        fig.add_trace(
            go.Scatter(x=x, y=y, name=name), row=(panel - 1) // 2 + 1, col=(panel - 1) % 2 + 1
        )

    def bar(panel: int, x: list[Any], y: list[Any], name: str) -> None:
        fig.add_trace(
            go.Bar(x=x, y=y, name=name), row=(panel - 1) // 2 + 1, col=(panel - 1) % 2 + 1
        )

    market = report["market"]
    dates = [r[0] for r in market]
    for name, column in (("Gold", 2), ("Silver", 5)):
        line(1, dates, [r[column] / market[0][column] for r in market], name)
    line(2, dates, [r[2] / r[5] for r in market], "GSR")
    line(3, dates, [r["correlation"] for r in report["market_features"]], "Correlation")
    holdout = report["holdout"]
    diagnostic = holdout["diagnostics"]
    labels = ["EG", "Gold ADF", "Silver ADF", "Gold KPSS", "Silver KPSS"]
    pvalues = [
        diagnostic.get("engle_granger_p"),
        diagnostic.get("gold_levels", {}).get("adf_p"),
        diagnostic.get("silver_levels", {}).get("adf_p"),
        diagnostic.get("gold_levels", {}).get("kpss_p"),
        diagnostic.get("silver_levels", {}).get("kpss_p"),
    ]
    bar(4, labels, pvalues, "Training diagnostics")
    details = holdout["models"]["rows"]
    times = [r["timestamp"] for r in details]
    for name in ("static_beta", "rolling_beta", "kalman_prior_beta"):
        line(5, times, [r.get(name) for r in details], name)
    line(6, times, [r.get("innovation") for r in details], "Prior innovation")
    line(7, times, [r.get("kalman_beta_sd") for r in details], "Posterior beta SD")
    line(8, times, [r.get("spread") for r in details], "Static residual")
    for name in ("spread_z", "innovation_z"):
        line(9, times, [r.get(name) for r in details], name)
    bar(10, ["Training AR(1)"], [holdout["models"]["mean_reversion"].get("half_life")], "Half-life")
    line(
        11,
        times,
        [r.get("high_variance_probability") for r in details],
        "High-variance probability",
    )
    line(11, times, [int(r.get("stable_regime", False)) for r in details], "Stable baseline")
    transition = holdout["models"].get("hmm_transition")
    if transition is not None:
        fig.add_trace(
            go.Heatmap(z=transition, x=["Low", "High"], y=["Low", "High"], zmin=0, zmax=1),
            row=6,
            col=2,
        )
    strategies = holdout["strategies"]
    simulation = strategies["kalman"]["simulation"]
    trades = simulation["trades"]
    fig.add_trace(
        go.Scatter(
            x=[r["timestamp"] for r in trades],
            y=[r["direction"] for r in trades],
            text=[r.get("reason", "order") for r in trades],
            mode="markers",
            name="Order direction",
        ),
        row=7,
        col=1,
    )
    for name, outcome in strategies.items():
        history = outcome["simulation"]["history"]
        t = [r["timestamp"] for r in history]
        line(14, t, [r["equity"] for r in history], name + " net")
        line(15, t, [r["drawdown"] for r in history], name + " drawdown")
    history = simulation["history"]
    ht = [r["timestamp"] for r in history]
    line(14, ht, [r["gross_equity"] for r in history], "Kalman gross")
    for name in ("gold_pnl", "silver_pnl"):
        line(16, ht, [r[name] for r in history], name)
    cost_names = ["gold_spread", "silver_spread", "slippage", "commission"]
    bar(17, cost_names, [sum(r[name] for r in trades) for name in cost_names], "Kalman costs")
    for name in ("gross_exposure", "net_exposure"):
        line(18, ht, [r[name] for r in history], name)
    sensitivity = report.get("parameter_sensitivity", [])
    if sensitivity:
        names = list(strategies)
        fig.add_trace(
            go.Heatmap(
                x=[str(r["entry"]) for r in sensitivity],
                y=names,
                z=[[r["returns"][name] for r in sensitivity] for name in names],
                colorscale="RdBu",
                zmid=0,
            ),
            row=10,
            col=1,
        )
    walk = report["walk_forward"]
    for name in strategies:
        line(
            20,
            [str(r["test"][0]) for r in walk],
            [r["returns"][name] for r in walk],
            name + " fold",
        )
    fig.update_layout(
        height=3200,
        title="Gold-silver research | "
        + report["manifest"]["data_kind"]
        + " | No live execution or empirical profitability claim",
        legend={"orientation": "h", "y": -0.025},
    )
    fig.write_html(str(path), include_plotlyjs=True)
