# Gold–Silver Statistical Arbitrage & Regime Research Engine

**Offline quantitative research | XAUUSD and XAGUSD | Python 3.12 | MIT**

This is a reproducible statistical research implementation, not a broker or
investment service. All supplied experiments use synthetic USD-per-troy-ounce
prices. Cointegration, regime stability and profitability are hypotheses,
not assumed properties of actual precious-metal markets.

## Research questions

1. Do training-only unit-root and cointegration diagnostics support a relationship?
2. How do static, rolling and Kalman hedge models behave out of sample?
3. Do mean-reversion hypotheses survive simulated spread, slippage and commission?
4. Does a causal market-regime filter change risk and outcomes?
5. How sensitive are results to entry thresholds, costs and hedge-leg delays?

## Architecture

```mermaid
flowchart TD
    A[Seeded synthetic quotes or permitted local data] --> B[Schema and UTC validation]
    B --> C[Backward as-of alignment and freshness flags]
    C --> D[Chronological train development holdout]
    D --> E[Training-only econometrics]
    E --> F[OLS rolling and Kalman]
    F --> G[Prior residuals and forward regimes]
    G --> H{Relationship and risk gates}
    H -->|Reject| I[Cash or paired exit]
    H -->|Accept| J[Next-event paired order]
    J --> K[Cash positions PnL and cost ledger]
    I --> K
    K --> L[Walk-forward bootstrap and sensitivity]
    L --> M[JSON manifest and interactive HTML]
```

## Quick start

From the repository root with Python 3.12 and uv installed:

```sh
uv sync --locked --python 3.12
uv pip install --require-hashes -r requirements-research.lock
uv run --no-sync python -m gold_silver_statarb.research --seed 42 --observations 600 --output research-output
```

The original dependency-free command also remains available:

```sh
uv run --no-sync gold-silver-statarb demo
```

Run an independent-price scenario using `--scenario independent`. The
research command refuses irregular or stale training grids. Other synthetic
scenarios are available for data and stress tests.

For authorized local CSV or Parquet input, use `--data` and a non-secret
`--permission-reference`. The canonical columns are timestamp, symbol, mid,
spread_bps. Use an explicit timezone, compatible units and a regular matched
grid. Do not commit source market datasets or private generated reports.

## Implemented research components

| Path | Responsibility |
|---|---|
| [market.py](../src/gold_silver_statarb/data/market.py) | Quote contracts, eight synthetic scenarios, causal join |
| [storage.py](../src/gold_silver_statarb/data/storage.py) | Local CSV/Parquet, sessions and byte hashes |
| [models.py](../src/gold_silver_statarb/models.py) | ADF, KPSS, Engle–Granger, Johansen, VECM, OLS, Kalman and OU |
| [regime.py](../src/gold_silver_statarb/regime.py) | Return features, Gaussian HMM and forward probabilities |
| [simulation.py](../src/gold_silver_statarb/simulation.py) | Signal execution, ounces, cash, costs and exposure controls |
| [risk.py](../src/gold_silver_statarb/risk.py) | Joint-volatility scaling and hedge-leg stress |
| [validation.py](../src/gold_silver_statarb/validation.py) | Time splits, walk-forward, Holm adjustment and block bootstrap |
| [calibration.py](../src/gold_silver_statarb/calibration.py) | Multi-seed synthetic calibration |
| [research.py](../src/gold_silver_statarb/research.py) | Experiment orchestration and CLI |
| [reporting.py](../src/gold_silver_statarb/reporting.py) | Interactive twenty-panel report |

Six comparisons share the same simulated starting capital and policy:
cash, ratio, static OLS, rolling OLS, Kalman and regime-adaptive Kalman.
The fixed training screen permits no new cointegration-based position if
evidence is insufficient. Dynamic estimates use only prior and current
observations; no smoothed HMM state or future fill price enters a signal.

## Evidence and limitations

The full research workflow installs a hash-resolved scientific environment,
checks linting and typing, runs the tests and produces JSON and HTML artifacts.
See [Actions](https://github.com/SatenderKumar3024/gold-silver-statarb/actions).
Inspect actual workflow conclusions; the existence of a workflow alone
does not establish that its run passed.

The simulated portfolio uses synthetic ounces, not broker lots. It does
not implement broker margin, swaps, financing, order routing, liquidation,
live feeds or a production service. Its primary fills are atomic
approximations; separate legging stress illustrates delayed and rejected hedges.
Terminal positions are marked rather than forcibly liquidated.

Read the [runtime guide](runtime-execution.md), [mathematical methodology](mathematical-foundation.md),
[data dictionary](data-dictionary.md), [references](references.md),
[financial data policy](../DATA_LICENSE.md), [disclaimer](../DISCLAIMER.md)
and [roadmap](../ROADMAP.md). Original software is MIT licensed.
