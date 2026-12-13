# Mathematical methods and numerical assumptions

## Data and features
Prices are positive USD per troy ounce. Log returns are
(r_t=\log(P_t/P_{t-1})); simple returns are (exp(r_t)-1).
The raw gold/silver ratio is not a stationary spread. Pearson correlation is
estimated over a trailing event window; it is not evidence of cointegration.

## Stationarity and long-run relationships
The ADF null is a unit root; KPSS has a stationarity null. Both use a constant;
ADF chooses lags by AIC, KPSS uses the library automatic lag rule. P-values
at table bounds are approximate. Nonrejection is not proof of a hypothesis.
The conservative screen requires complementary level/difference results,
Engle–Granger p below 0.05, and Johansen trace rank one at 95%.
Engle–Granger uses the library cointegration-specific critical values.
Johansen uses a constant specification and one differenced lag, with trace
and maximum eigenvalue results recorded. Conditional VECM fits rank one
with a constant outside the cointegration relation; the fixed lag choice
is a disclosed modeling simplification, not a statistically selected optimum.
See models.py and the statistical-reference test.

## Hedge estimation
With x=log(silver), y=log(gold), fit y=alpha+beta*x+epsilon by OLS.
Static coefficients remain frozen within the fold. Rolling coefficients use
only the preceding 50 or more observations. The Kalman filter centers x on
its training mean to improve numerical conditioning.

```text
theta_prior = theta_previous
P_prior     = P_previous + Q
innovation  = y - H theta_prior
S           = H P_prior H' + R
K           = P_prior H' / S
theta_post  = theta_prior + K innovation
P_post      = (I-KH) P_prior (I-KH)' + K R K'
```

Q is diagonal with variance 1e-6 per event; R=2.5e-5 in squared log-price units.
Initial diagonal covariance is 0.01. These are fixed research assumptions,
not empirically calibrated noise parameters. Trading signals use the prior
innovation divided by sqrt(S), never posterior fitted residuals or smoothed states.
Tests check the first predicted variance, innovation and covariance PSD.

## Spread and mean reversion
For static residual e, trailing Z compares e(t) with the preceding window.
Zero variance yields no signal. Fit e(t)=a+phi*e(t-1)+noise. For 0<phi<1,
mu=a/(1-phi), kappa=-log(phi)/dt, half-life=log(2)/kappa, and
sigma=SD(noise)*sqrt(2*kappa/(1-phi^2)). dt is one regular event by default.
Half-life is unavailable outside the monotonic OU regime. Dynamic residuals
are not assumed to have fixed-coefficient cointegration properties.

## Regimes and risk
The baseline gate combines trailing gold volatility and deviation of rolling
beta from its static estimate. The two-state Gaussian HMM fits training-only
standardized returns from three fixed seeds; convergence is required.
States are ordered by training emission variance. Forward recursion uses
the previous probabilities and transition matrix multiplied by the current
Gaussian likelihood, normalized in log space. The high-variance gate uses
the filtered, not smoothed, probability. If optional HMM fitting is unavailable,
the adaptive baseline remains explicitly labeled.

For a positive beta, silver notional is -beta times gold notional. Gross
budget is divided by (1+beta) and converted to ounces using execution prices,
then rounded toward zero. Portfolio volatility uses the sample standard
deviation of (gold log return - beta*silver log return)/(1+beta), not a
gold-only volatility proxy. The dynamic strategies reduce size if current
paired volatility exceeds the training target.

## Execution and evaluation
Signals schedule orders at least one event later. The simulated mark is mid;
cost=full spread bps/2 plus adverse slippage and commission applied once
to each traded notional. Equity=cash+gold ounces*gold mid+silver ounces*silver
mid. Realized and unrealized PnL reconcile to gross equity less costs.
Gross/net limits and drawdown suspension are checked at each available event;
gaps can cause marked exposure to exceed a limit before the next fill.
There is no actual broker margin, financing or liquidation model.

Fixed 60/20/20 chronological partitions isolate the final holdout. Models
are refitted on all pre-holdout observations without policy tuning.
Sensitivity and rolling validation are restricted to development data.
Block bootstrap uses circular blocks and fixed seeds for mean per-event
returns. Holm adjustment is available for a specified family of p-values.
Unannualized event metrics do not imply annual trading performance.
No trade, negative or inconclusive outcomes are retained.

See [tests](../tests), [runtime execution](runtime-execution.md) and
[references](references.md).
