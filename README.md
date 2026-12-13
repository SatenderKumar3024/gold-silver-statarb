# gold-silver-statarb
Quantitative relative-value research for XAUUSD and XAGUSD: cointegration, dynamic hedging, market regimes, cost-aware backtesting and statistical validation.

---

# Gold–Silver Statistical Arbitrage & Regime Research Engine

**Quantitative finance · Financial econometrics · Dynamic hedging · Risk-aware backtesting**

| Research edition | Instruments | Runtime | Verified release |
|---|---|---|---|
| Synthetic-first, offline | XAUUSD / XAGUSD | Python 3.12 | [v0.1.0.dev0](https://github.com/SatenderKumar3024/gold-silver-statarb/releases/tag/v0.1.0.dev0) |

[Research dashboard (HTML)](https://github.com/SatenderKumar3024/gold-silver-statarb/releases/download/v0.1.0.dev0/research.html) · [Full research data (JSON)](https://github.com/SatenderKumar3024/gold-silver-statarb/releases/download/v0.1.0.dev0/research.json) · [Verified research workflow](https://github.com/SatenderKumar3024/gold-silver-statarb/actions/runs/49108303052)

> **Research boundary:** The published results use synthetic data, not historical precious-metal quotes. The engine does not send live orders or establish an empirical trading edge.

## 1. What problem does this project solve?

Gold and silver may move together, but correlation does not guarantee that their relative prices return to a stable relationship. This engine tests whether a statistical relationship is supported, estimates a hedge, simulates paired positions, and evaluates their cost-adjusted behavior on unseen observations.

The main question is not “will gold rise?” It is “does the relationship between gold and silver exhibit a measurable deviation, and does a simulated convergence strategy survive realistic research constraints?”

| Concept | Role in the system |
|---|---|
| Correlation | Measures joint movement of returns |
| Cointegration | Tests a possible stationary long-run combination of nonstationary prices |
| Hedge ratio | Estimates relative exposure rather than blindly trading equal ounces |
| Spread / innovation | Measures deviation from the estimated relationship |
| Market regime | Screens for volatility or relationship instability |
| Paired execution | Converts signals into signed gold/silver quantities and a cost ledger |
| Out-of-sample evaluation | Separates model fitting from subsequent performance measurement |

## 2. Complete system architecture

~~~mermaid
flowchart TD
    G["XAUUSD — gold quotes"] --> D["Validated quote schema"]
    S["XAGUSD — silver quotes"] --> D
    D --> A["UTC as-of synchronization"]
    A --> P["Chronological split"]
    P --> E["ADF / KPSS / Engle-Granger / Johansen"]
    E --> H["Static OLS / Rolling OLS / Kalman"]
    H --> Z["Spread, prior innovation and Z-score"]
    Z --> R["Volatility and forward HMM regime gate"]
    R --> Q{"Signal and risk conditions"}
    Q -->|Eligible| X["Schedule next-event paired fill"]
    Q -->|Not eligible| N["Abstain or schedule exit"]
    X --> L["Cash, quantities, PnL and transaction costs"]
    N --> L
    L --> V["Holdout, walk-forward, bootstrap and sensitivity"]
    V --> O["JSON manifest and 20-panel HTML report"]
    classDef data fill:#1d4ed8,color:#fff,stroke:#1e3a8a
    classDef model fill:#6d28d9,color:#fff,stroke:#4c1d95
    classDef risk fill:#92400e,color:#fff,stroke:#78350f
    classDef engine fill:#0f766e,color:#fff,stroke:#134e4a
    classDef output fill:#166534,color:#fff,stroke:#14532d
    class G,S,D,A,P data
    class E,H,Z,R model
    class Q,N risk
    class X,L,V engine
    class O output
~~~

The orchestration entry point is [research.py](src/gold_silver_statarb/research.py). It prepares data, fits models within chronological folds, builds signal streams, runs the simulator and writes research artifacts. The detailed function-level diagrams are in [runtime-execution.md](docs/runtime-execution.md).

## 3. Financial data engineering

### Input contract

| Field | Meaning | Example (illustrative) |
|---|---|---|
| timestamp | Timezone-aware UTC observation | 2020-01-01T00:00:00+00:00 |
| symbol | Instrument | XAUUSD or XAGUSD |
| mid | Positive USD price per troy ounce | 1800.00 or 24.00 |
| spread_bps | Full bid-ask spread in basis points | 2.0 |

The engine can generate deterministic synthetic quote pairs or load authorized local CSV/Parquet files. It rejects invalid prices, nonfinite numbers, unsupported symbols and duplicate instrument timestamps.

The join selects the latest available quote for each instrument at or before the current timestamp. A freshness flag indicates whether a pair is eligible. The research CLI uses zero allowed quote age and requires a regular fresh training grid. Asynchronous data can be tested with the data adapter, but should not be interpreted as a supported irregular-grid strategy run.

~~~mermaid
flowchart LR
    A["Raw quotes"] --> B["Validate price, spread and UTC"]
    B --> C["Sort and reject duplicates"]
    C --> D["Backward as-of join"]
    D --> E{"Both quotes fresh?"}
    E -->|Yes| F["Eligible matched pair"]
    E -->|No| G["Stale flag / abstain"]
~~~

**Implementation:** [market.py](src/gold_silver_statarb/data/market.py), [storage.py](src/gold_silver_statarb/data/storage.py), [data dictionary](docs/data-dictionary.md).

### Controlled synthetic scenarios

| Scenario | Research purpose |
|---|---|
| cointegrated | Common stochastic trend with mean-reverting residual |
| independent | Negative control with independent random walks |
| correlated | Correlated changes without an imposed stationary residual |
| dynamic | Time-varying hedge relationship |
| break | Relationship disruption |
| volatility | Changing volatility conditions |
| asynchronous | Timestamp alignment and missing-observation tests |
| wide_spread | Higher transaction-cost conditions |

These are deliberately constructed scenarios; they are not observations of actual markets.

## 4. Financial features and statistical relationship

Let $G_t$ and $S_t$ denote the gold and silver USD-per-ounce prices.

$$
R_t = \frac{G_t}{S_t}, \qquad
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
$$

If illustrative gold is $1,800 and silver is $24, the raw gold/silver ratio is 75. The ratio provides a benchmark, not proof of stationarity. Simple returns and trailing return correlation are also recorded.

### Econometric screening

| Test | Null or purpose | How the engine uses it |
|---|---|---|
| ADF | Unit root | Checks levels and first differences |
| KPSS | Stationarity | Complementary checks on levels and differences |
| Engle–Granger | No cointegration | Tests a residual-based long-run relationship |
| Johansen | Cointegration rank | Records trace and maximum-eigenvalue statistics |
| VECM | Conditional error-correction model | Fits only when the conservative relationship screen passes |

The current cointegration-based strategies require complementary level/difference diagnostics, Engle–Granger p below 0.05, and Johansen trace rank one at the 95% threshold. Failure of the gate suppresses new cointegration-based signals; the ratio benchmark is not subject to that cointegration gate.

This is a conservative research screen, not statistical certainty. KPSS table-bound p-values, fixed lag assumptions and regime changes require careful interpretation.

**Implementation:** [models.py](src/gold_silver_statarb/models.py), [calibration.py](src/gold_silver_statarb/calibration.py).

## 5. Static, rolling and dynamic hedge estimation

### 5.1 Static ordinary least squares (OLS)

Set $x_t=\ln(S_t)$ and $y_t=\ln(G_t)$.

$$
y_t = \alpha + \beta x_t + \varepsilon_t
$$

OLS fits the intercept and slope from training observations. The spread is the residual:

$$
e_t = y_t - \hat{\alpha} - \hat{\beta}x_t
$$

The estimated log-price slope is an elasticity, not a silver quantity or broker lot size. Static coefficients remain fixed throughout an evaluation fold.

### 5.2 Rolling OLS

The rolling model refits using preceding observations only (at least 50 in the current implementation). It adapts the slope as the relationship changes. Its residual history builds during evaluation, so rolling signals have a warm-up interval.

### 5.3 Kalman filter

The filter maintains an evolving intercept and hedge slope, plus their uncertainty. It uses a centered silver log-price observation for numerical conditioning.

| Stage | Equation | Meaning |
|---|---|---|
| Prediction | $\theta^-_t=\theta_{t-1}$ | Random-walk state prediction |
| Prior covariance | $P^-_t=P_{t-1}+Q$ | Add process uncertainty |
| Innovation | $\nu_t=y_t-H_t\theta^-_t$ | Difference from prior prediction |
| Innovation variance | $S_t=H_tP^-_tH_t^\top+R$ | Predictive uncertainty |
| Gain | $K_t=P^-_tH_t^\top/S_t$ | Weight given to new evidence |
| Update | $\theta_t=\theta^-_t+K_t\nu_t$ | Updated hedge state |

The covariance update uses the Joseph form. The dynamic signal uses the prior standardized innovation $\nu_t/\sqrt{S_t}$ and the prior hedge slope, rather than the posterior fitted residual. Process and measurement noise are fixed research assumptions, not empirically calibrated parameters.

~~~mermaid
flowchart LR
    A["Previous hedge and covariance"] --> B["Predict state"]
    B --> C["Current gold/silver observation"]
    C --> D["Prior innovation and uncertainty"]
    D --> E["Signal with prior beta"]
    D --> F["Update posterior state"]
    F --> A
~~~

**Implementation:** [models.py](src/gold_silver_statarb/models.py), [signal_sets in research.py](src/gold_silver_statarb/research.py).

## 6. Spread, Z-score and mean reversion

A trailing standardized static residual compares the current deviation to earlier residuals:

$$
z_t=\frac{e_t-\mu_{t-1,w}}{\sigma_{t-1,w}}
$$

The default trailing window is 20 observations; the current residual is excluded from the reference window. Zero dispersion or insufficient history yields no signal.

For mean-reversion diagnostics the engine fits an AR(1) residual model:

$$
e_t=a+\phi e_{t-1}+\eta_t
$$

For $0<\phi<1$, the corresponding Ornstein–Uhlenbeck parameters include

$$
\kappa=-\frac{\ln\phi}{\Delta t},\qquad
\mu=\frac{a}{1-\phi},\qquad
t_{1/2}=\frac{\ln 2}{\kappa}
$$

Half-life describes the modeled speed of reversion in event-time units. It is not a guaranteed holding period. Estimates outside the supported monotonic OU regime are unavailable.

## 7. Market regime intelligence

The baseline stability gate compares rolling beta with its static estimate and trailing gold volatility with a training-derived threshold. A two-state Gaussian hidden Markov model (HMM) is fitted on training-only standardized gold returns, using three fixed initialization seeds and a convergence requirement.

The state with greater emission variance is labeled high variance. At evaluation time the engine computes forward-filtered probabilities from the previous state probabilities, transition matrix and current observation. It does not use backward smoothing or future observations to make a decision.

For the adaptive model, a new signal requires the cointegration screen, acceptable hedge slopes, stable baseline conditions and, when available, filtered high-variance probability below 0.5. If HMM fitting is unavailable, the output explicitly labels the baseline-only fallback.

**Implementation:** [regime.py](src/gold_silver_statarb/regime.py).

## 8. How the strategy generates simulated positions

The project compares six alternatives under a common execution policy.

| Model | Signal source | Hedge model |
|---|---|---|
| Cash | None | No positions |
| Ratio | Standardized log gold/silver ratio | Beta = 1 |
| Static | Standardized OLS residual | Frozen training slope |
| Rolling | Standardized rolling residual | Trailing regression |
| Kalman | Standardized prior innovation | Dynamic prior slope |
| Adaptive | Kalman innovation with regime gate | Dynamic prior slope |

The default policy enters only when the absolute signal is at least 2 and below 4, and all relevant gates allow entry. Positive deviations schedule short gold / long silver; negative deviations schedule long gold / short silver. These are model rules for the simulated spread, not live trading instructions.

~~~mermaid
flowchart TD
    A["Current eligible pair and signal"] --> B{"Position open?"}
    B -->|No| C{"Allowed, 2 <= abs(z) < 4?"}
    C -->|No| D["Remain flat"]
    C -->|Yes| E{"Sign of z"}
    E -->|Positive| F["Schedule short gold / long silver"]
    E -->|Negative| G["Schedule long gold / short silver"]
    B -->|Yes| H{"Exit or risk condition?"}
    H -->|Yes| I["Schedule paired exit"]
    H -->|No| J{"Dynamic rebalance due?"}
    J -->|Yes| K["Schedule revised hedge quantities"]
    J -->|No| L["Hold and mark positions"]
    F --> M["Fill at a later eligible event"]
    G --> M
    I --> M
    K --> M
~~~

Exit conditions include absolute Z-score at or below 0.5, at or above 4, a maximum holding period of 20 events, loss of permission or a risk condition. Dynamic rebalancing is checked every five events by default. The simulator never assumes that a signal and its fill occur at the same timestamp.

## 9. Financial-unit conversion: how a hedge becomes quantities

The engine first allocates a gross USD notional budget $B$, then converts to signed ounces using the execution-event prices. For positive beta and direction $d$ equal to +1 or -1:

$$
N_G=\frac{dB}{1+\beta},\qquad N_S=-\beta N_G
$$

$$
q_G=\frac{N_G}{G},\qquad q_S=\frac{N_S}{S}
$$

The quantities are rounded toward zero to the synthetic instrument steps.

### Worked example (illustrative numbers, not an experiment result)

Assume the simulated account has $100,000 equity, a gross exposure limit of 50%, the engine's 0.99 headroom factor, no volatility reduction, a positive hedge slope of 0.9 and a negative-deviation signal.

| Calculation | Result |
|---|---:|
| Gross budget | $49,500.00 |
| Gold notional before rounding | +$26,052.63 |
| Silver notional before rounding | -$23,447.37 |
| Illustrative fill prices | Gold $1,800 / silver $24 |
| Rounded gold quantity (0.01 oz step) | +14.47 oz |
| Rounded silver quantity (0.1 oz step) | -976.9 oz |
| Actual gross notional after rounding | $49,491.60 |
| Actual signed net notional | +$2,600.40 |

This demonstrates why equal numbers of ounces would not create the modeled monetary hedge. The example does not use actual broker lots, leverage or margin specifications.

## 10. Execution, transaction costs and portfolio accounting

~~~mermaid
sequenceDiagram
    participant M as Model
    participant S as Simulator
    participant L as Portfolio ledger
    M->>S: Signal at event t
    S->>S: Schedule direction, beta and size
    Note over S: Minimum delay of one event
    S->>S: Check later quote eligibility
    S->>S: Convert notional to rounded ounces
    S->>L: Apply paired fill and explicit costs
    L-->>S: Cash, realized and unrealized PnL
    S->>L: Mark both legs at each event
    L-->>M: Exposure and drawdown used by simulation gates
~~~

For each traded leg, the simulator charges half the full bid-ask spread, slippage and commission once per quantity change.

$$
C=\sum_{i\in\{G,S\}}|\Delta q_i|P_i
\left(\frac{s_i/2+\ell+c}{10000}\right)
$$

Here $s_i$ is full spread in basis points, $\ell$ is slippage and $c$ is commission. At 2 bps full spread, 1 bps slippage and 0.5 bps commission, the illustrative entry above costs approximately $12.37.

$$
\text{Equity}_t=\text{Cash}_t+q_GG_t+q_SS_t
$$

Gross exposure is $|q_GG_t|+|q_SS_t|$; net exposure is the signed sum. The ledger records realized/unrealized PnL for each leg, cash, cumulative costs, exposure, drawdown and order events. Open terminal positions are marked, not automatically liquidated.

**Implementation:** [simulation.py](src/gold_silver_statarb/simulation.py).

## 11. Risk architecture and default research policy

| Control | Default / behavior |
|---|---|
| Starting capital | $100,000 synthetic USD |
| Gross and absolute net notional limits | 50% of equity each |
| Drawdown suspension | 15% |
| Entry / convergence exit / deviation stop | 2 / 0.5 / 4 standard deviations |
| Order delay | One event |
| Maximum holding period | 20 events |
| Dynamic rebalance interval | Five events |
| Synthetic quantity limits | 1,000 gold oz / 100,000 silver oz |
| Slippage / commission | 1 / 0.5 bps |
| Data gaps | Suppress signals for the rest of that fold until refitting |
| Joint volatility scaling | Reduce dynamic-strategy budget when paired volatility exceeds training target |

Limits are checked at available events; a gap can cause marked exposure to exceed limits before a delayed exit fills. Main simulation fills are atomic approximations. Separate stress tests model a delayed silver hedge or rejected hedge with gold-leg unwind. The project does not implement broker margin, financing, swaps, partial fills or forced liquidation.

**Implementation:** [risk.py](src/gold_silver_statarb/risk.py), [simulation.py](src/gold_silver_statarb/simulation.py).

## 12. Research validation: preventing future-data leakage

The default 600-observation demonstration uses fixed chronological partitions.

~~~mermaid
flowchart LR
    A["Training: 360 (60%)"] --> B["Development: 120 (20%)"]
    A --> C["Refit on first 480 observations"]
    B --> C
    C --> D["Final holdout: 120 (20%)"]
    A --> E["Rolling training / evaluation folds"]
    B --> E
    B --> F["Parameter and cost sensitivity"]
    D --> G["Final reported results"]
    classDef fit fill:#1d4ed8,color:#fff
    classDef dev fill:#92400e,color:#fff
    classDef hold fill:#166534,color:#fff
    class A,C,E fit
    class B,F dev
    class D,G hold
~~~

Models are refitted on all pre-holdout data with the same fixed policy. Development sensitivity does not tune the final holdout. Circular block bootstrap intervals estimate uncertainty in mean event returns. The experiment retains cash and inconclusive outcomes and records seed, input hashes, configuration and dependency information. Multi-seed calibration tests controlled positive and negative relationship scenarios.

The project does not yet implement full Deflated Sharpe Ratio, Probability of Backtest Overfitting or formal structural-break test validation. See [validation.py](src/gold_silver_statarb/validation.py) and [ROADMAP.md](ROADMAP.md).

## 13. Actual verified experiment results

These are **synthetic holdout results**, obtained from the [recorded research run](https://github.com/SatenderKumar3024/gold-silver-statarb/actions/runs/49108015900), seed 42, 600 observations, 120 final holdout observations and synthetic starting capital of $100,000.

| Model | Net return | Maximum drawdown | Costs (USD) | Fills |
|---|---:|---:|---:|---:|
| Cash | 0.000% | 0.000% | 0.00 | 0 |
| Ratio | 1.194% | 0.194% | 199.79 | 16 |
| Static OLS | 0.437% | 0.381% | 186.83 | 15 |
| Rolling OLS | 1.046% | 0.216% | 156.14 | 13 |
| Kalman | 0.372% | 0.408% | 144.42 | 13 |
| Regime-adaptive | 0.100% | 0.119% | 67.49 | 6 |

The simple ratio benchmark had the highest return in this particular synthetic run. More complex models did not automatically produce greater returns. This is one controlled experiment, not an estimate of expected live profitability.

[Full experiment summary](reports/research_summary.md) · [Download interactive HTML report](https://github.com/SatenderKumar3024/gold-silver-statarb/releases/download/v0.1.0.dev0/research.html)

The report contains twenty panels covering normalized prices, ratios, trailing correlation, econometric diagnostics, hedge coefficients, spread, innovations, uncertainty, half-life, regimes, order events, equity, drawdown, leg-level PnL, costs, exposures, sensitivity and walk-forward performance. Download and open the HTML file in a browser; it is a self-contained report, not a continuously hosted dashboard.

## 14. How to run the project

Install Python 3.12 and uv, then clone:

~~~bash
git clone https://github.com/SatenderKumar3024/gold-silver-statarb.git
cd gold-silver-statarb
uv sync --locked --python 3.12
uv pip install --require-hashes -r requirements-research.lock
~~~

Run the full experiment:

~~~bash
uv run --no-sync python -m gold_silver_statarb.research --seed 42 --observations 600 --output research-output
~~~

Open research-output/research.html and inspect research-output/research.json. For a negative-control scenario:

~~~bash
uv run --no-sync python -m gold_silver_statarb.research --scenario independent --seed 42 --output research-independent
~~~

For the minimal dependency-free demonstration:

~~~bash
uv run --no-sync gold-silver-statarb demo
~~~

For permitted local data, use --data with a local CSV or Parquet path and --permission-reference with a non-secret licensing reference. The data must satisfy the canonical schema and regular-grid requirements. Keep private datasets and generated reports outside version control.

## 15. Repository map: where the logic lives

| File / directory | Responsibility |
|---|---|
| [data/market.py](src/gold_silver_statarb/data/market.py) | Quotes, synthetic scenarios, as-of alignment |
| [data/storage.py](src/gold_silver_statarb/data/storage.py) | Local data adapters and provenance |
| [models.py](src/gold_silver_statarb/models.py) | Econometrics, OLS, Kalman, OU |
| [regime.py](src/gold_silver_statarb/regime.py) | Financial features and forward regime probabilities |
| [simulation.py](src/gold_silver_statarb/simulation.py) | Signal lifecycle, fills, cash and positions |
| [risk.py](src/gold_silver_statarb/risk.py) | Volatility scaling and legging stress |
| [validation.py](src/gold_silver_statarb/validation.py) | Chronological evaluation and bootstrap |
| [calibration.py](src/gold_silver_statarb/calibration.py) | Multi-seed relationship calibration |
| [research.py](src/gold_silver_statarb/research.py) | End-to-end orchestration |
| [reporting.py](src/gold_silver_statarb/reporting.py) | Interactive output |
| [tests/](tests/) | Numerical, integration and temporal checks |
| [docs/](docs/) | Technical reference and diagrams |
| [.github/workflows/](.github/workflows/) | CI, research and release automation |

## 16. Technology stack and verified quality

Python, NumPy, SciPy, pandas, statsmodels, hmmlearn, PyArrow and Plotly form the scientific research environment; uv resolves the hash-locked dependencies. Ruff, mypy and pytest provide quality gates.

| Release verification | Recorded outcome |
|---|---|
| Automated tests | 29 passed |
| Statement coverage | 97% reported on scientific workflow |
| [Foundation CI](https://github.com/SatenderKumar3024/gold-silver-statarb/actions/runs/49108303089) | Passed |
| [Research workflow](https://github.com/SatenderKumar3024/gold-silver-statarb/actions/runs/49108303052) | Passed |
| [Release workflow](https://github.com/SatenderKumar3024/gold-silver-statarb/actions/runs/49108652729) | Passed; wheel and research artifacts published |

These are verified preview results from the implementation release, not a guarantee of future runs. The scientific test run emitted statistical interpolation warnings. See [Actions](https://github.com/SatenderKumar3024/gold-silver-statarb/actions) for subsequent checks.

## 17. Further reading, limitations and license

- [Mathematical methodology](docs/mathematical-foundation.md)
- [Runtime execution and data journey](docs/runtime-execution.md)
- [Data dictionary](docs/data-dictionary.md)
- [Academic references](docs/references.md)
- [Development roadmap](ROADMAP.md)
- [Financial data licensing](DATA_LICENSE.md)
- [Security policy](SECURITY.md)
- [MIT license](LICENSE)
- [Financial disclaimer](DISCLAIMER.md)

The current published edition is a verified synthetic research preview. Licensed empirical data, independent numerical validation, performance profiling, further statistical diagnostics and stable-release acceptance remain outstanding. Neither the example calculations nor the synthetic results constitute investment advice or demonstrated market profitability.
