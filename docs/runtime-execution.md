# Runtime, data journey and operational boundaries

The implemented system is an offline, finite research experiment. There is no
continuous live loop, broker adapter, database daemon or restart reconciliation.
The following diagrams describe implemented calls, not a deployed trading robot.

## 1. Context and trust boundary

```mermaid
flowchart LR
    U[Researcher] -->|seed or authorized local file| C[Research CLI]
    D[Local CSV or Parquet] --> C
    C --> R[Offline research package]
    R -->|JSON and HTML| O[Local output directory]
    G[GitHub Actions] -->|synthetic data only| R
    O -.->|manual permitted publication only| U
```

## 2. Component architecture and data pipeline

```mermaid
flowchart TD
    C[research.main] --> Q[synthetic_quotes or load_quotes]
    Q --> V[Quote and validate]
    V --> S[synchronize]
    S --> E[experiment]
    E --> P[partitions]
    P --> F[evaluate]
    F --> A[econometrics]
    F --> M[signal_sets]
    M --> K[Kalman.step and trailing_z]
    M --> H[GaussianRegime.filter]
    M --> B[paired_volatility and volatility_scale]
    A --> M
    M --> X[simulate]
    X --> L[Portfolio and Leg]
    E --> W[walk_windows and block_interval]
    E --> J[fingerprint and manifest]
    J --> R[reporting.write_html]
```

## 3. Chronological lifecycle

```mermaid
sequenceDiagram
    participant CLI
    participant Data
    participant Models
    participant Book
    participant Reports
    CLI->>Data: Validate and backward-align UTC quotes
    Data-->>CLI: Pairs with original timestamps and eligibility
    CLI->>Models: Training interval only
    Models-->>CLI: Fitted parameters and evidence screen
    loop Each evaluation timestamp
        CLI->>Book: Fill previously scheduled order if eligible
        CLI->>Models: Current pair, prior state
        Models-->>CLI: Prior innovation, beta and gate
        CLI->>Book: Schedule next-event entry, exit or rebalance
        Book-->>CLI: Cash, PnL, exposures and costs
    end
    CLI->>Reports: Recorded histories and experiment metadata
```

## 4. Decision and state transitions

```mermaid
stateDiagram-v2
    [*] --> Flat
    Flat --> EntryPending: Valid deviation and allowed
    EntryPending --> Open: Eligible next-event fill
    EntryPending --> Flat: Stale quote or rejected order
    Open --> RebalancePending: Dynamic interval and allowed
    RebalancePending --> Open: Fill or reject
    Open --> ExitPending: Normalization stop hold limit or risk gate
    ExitPending --> Flat: Eligible exit fill
    ExitPending --> ExitPending: Wait for eligible pair
    Open --> Open: Mark to market
    Flat --> Suspended: Drawdown suspension
    Suspended --> [*]: End of experiment
    Flat --> [*]: End of experiment
    Open --> [*]: Report open marked position
```

## 5. Feedback and error handling

```mermaid
flowchart TD
    A[Prior positions and model state] --> B[Observe current quote]
    B --> C[Fresh regular data?]
    C -->|No| D[Abstain until refit]
    C -->|Yes| E[Update causal model]
    E --> F[Evaluate risk and signal]
    F --> G[Schedule next event]
    G --> H[Fill or reject]
    H --> I[Reconcile cash equity and exposure]
    I --> A
    D --> I
```

An invalid file or training grid fails the experiment explicitly. A stale or
irregular evaluation grid suppresses model signals for the remainder of that
fold; the next independently fitted fold may resume. A stale entry is
cancelled; an exit waits for eligible data. A rejected atomic hedge is not
reported as filled. The separate legging-stress function records a delayed
second leg or a rejected hedge followed by first-leg unwind. If fresh data
never returns, the stress result records the unresolved hedge.

## 6. Example data journey (illustrative, not market data)

| Stage | Function | Input / output |
|---|---|---|
| Normalize | Quote | XAUUSD 1800, XAGUSD 24, UTC timestamp, full spread bps |
| Join | synchronize | Both quote times no later than decision timestamp |
| Fit | econometrics, ols | Earlier training prices; diagnostics and fixed hedge |
| Predict | Kalman.step | Prior innovation, predictive variance, prior beta |
| Decide | signal_sets | Standardized innovation; gate, size scale and target direction |
| Convert | hedge_quantities | Example beta 0.9, gross 49,500 USD -> rounded synthetic ounces |
| Execute | simulate, fill | Next eligible event; mid fill, explicit one-time costs |
| Account | Portfolio, Leg | Cash plus marked position value, realized/unrealized PnL |
| Validate | experiment | Development sensitivity and separate final holdout |
| Output | reporting.write_html | Experiment-generated charts, not hypothetical performance |

The fill price is not available to the earlier signal. Quantity conversion
uses the eligible execution-event prices and the previously scheduled
direction, beta and scale. This assumes sizing at the execution event,
not submission of an actual broker order.

## 7. CI and artifacts

```mermaid
flowchart LR
    A[Branch push or manual demo] --> B[Locked install]
    B --> C[Ruff mypy pytest]
    C --> D[Offline synthetic run]
    D --> E[JSON and HTML artifact]
    C -->|Failure| F[No verified release]
```

The repository stores source and documentation, not real market data.
Artifacts must be separately reviewed for licensing and confidentiality.
