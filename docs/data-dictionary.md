# Data dictionary and provenance

| Field | Type | Unit / constraint |
|---|---|---|
| timestamp | timezone-aware datetime | UTC normalized; explicit source timezone required |
| symbol | string | XAUUSD or XAGUSD |
| mid | finite positive float | USD per troy ounce |
| spread_bps | finite nonnegative float | full bid-ask spread in basis points |
| eligible | bool | both aligned quotes within configured staleness |
| beta | finite float | log-price elasticity; not contract lots |
| gold_oz, silver_oz | signed float | synthetic troy ounces |
| equity, cash, costs | float | USD |
| gross_exposure, net_exposure | float | USD notional |
| innovation | float | log-price units |
| innovation_variance | float | squared log-price units |
| high_variance_probability | float or null | forward probability, [0,1] |

The join uses the union of quote timestamps and selects only observations
at or before the decision timestamp. Pre-pair events are omitted; stale
pairs are flagged. Duplicate instrument timestamps are rejected. Explicit
session filters use half-open timezone-aware intervals supplied by the
researcher. No broker trading-calendar assumptions are built in.

Local CSV and Parquet use the same four canonical input columns. Parquet
requires the optional scientific environment. Local data use must have
a permission reference. The adapter records a byte SHA-256, source label,
format, units and byte length; it does not certify licensing.

Synthetic scenarios: independent random walks, correlated noncointegrated
walks, cointegrated residual, dynamic hedge, structural break, volatility
change, asynchronous observations and wide spreads. They are not actual
market history. The experiment currently requires a regular fresh training
grid; asynchronous fixtures exercise synchronization, not empirical backtests.

Source datasets and private reports should remain outside version control.
See [DATA_LICENSE.md](../DATA_LICENSE.md).
