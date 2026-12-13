# System Architecture

## Research charter

This project investigates the statistical relationship between gold
(XAUUSD) and silver (XAGUSD). Cointegration, mean reversion and trading
profitability are hypotheses to be tested, not assumed properties.

## Current implementation

The foundation generates synthetic daily USD-per-ounce observations
and produces a reproducible JSON summary. No broker connection,
historical-data ingestion or live execution is implemented.

```mermaid
flowchart TD
    A[CLI arguments] --> B[Input validation]
    B --> C[Seeded synthetic generator]
    C --> D[Gold and silver observations]
    D --> E[Ratio and SHA-256 fingerprint]
    E --> F[JSON research summary]
    B -->|Invalid input| G[CLI error]
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| data/synthetic.py | Generate controlled stochastic scenarios |
| cli.py | Parse inputs and produce reproducible summaries |
| tests/test_foundation.py | Verify deterministic behavior |
| .github/workflows/ci.yml | Automate software quality checks |

## Planned research architecture

```mermaid
flowchart TD
    A[Licensed market data or synthetic data] --> B[Validation and synchronization]
    B --> C[Stationarity and cointegration]
    C --> D[Static and dynamic hedge estimation]
    D --> E[Residual and mean-reversion models]
    E --> F[Market regime classification]
    F --> G[Strategy signals and risk controls]
    G --> H[Simulated two-leg execution]
    H --> I[Walk-forward validation]
    I --> J[Research dashboard]
```

The planned architecture is not yet implemented.

## Run the foundation

Requires Python 3.12 or newer and uv.

```sh
uv sync --locked
uv run gold-silver-statarb demo --seed 42 --observations 64
```

Select `--scenario independent` for the independent-price scenario.

## Research safeguards

- Preserve chronological ordering and avoid future-data leakage.
- Distinguish statistical hedge coefficients from trade quantities.
- Account for execution costs before evaluating strategy performance.
- Keep synthetic and empirical results explicitly separated.
- Do not transmit live orders or include account credentials.

## Limitations

The generator uses UTC calendar days rather than trading sessions.
It does not model actual spreads, liquidity, financing or contract
specifications. No empirical trading conclusions can be drawn from
the synthetic demonstration.
