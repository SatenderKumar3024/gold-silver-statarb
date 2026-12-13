# Development roadmap

| Area | Research edition | Remaining before stable release |
|---|---|---|
| Data | Validated quotes, synthetic scenarios, local adapters, causal join | Provider permission and actual calendar validation |
| Econometrics | ADF/KPSS, Engle–Granger, Johansen, conditional VECM, calibration | Lag-selection and structural-break reference validation |
| Hedge and spread | OLS, rolling OLS, Kalman Joseph update, AR(1)/OU | Independent covariance and parameter uncertainty study |
| Regime | Baseline gate, two-state forward HMM | Broader regime validation and refit comparison |
| Simulation | Six comparisons, costs, rebalancing, limits, legging stress | Partial fills, broker-specific financing and margin are outside this edition |
| Validation | Chronological holdout, rolling folds, block bootstrap, sensitivity | Locked empirical holdout, DSR/PBO when suitable, larger Monte Carlo |
| Reporting | JSON and interactive HTML | More empirical diagnostics and performance profiling |
| Publication | Development package and automated checks | Formal stable-release acceptance review |

Project 01 and Project 02 remain optional integrations. No unrelated project
is changed and no private code is copied into this public repository.
