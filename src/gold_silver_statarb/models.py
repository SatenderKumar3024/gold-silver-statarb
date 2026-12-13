"""Causal hedge, spread, mean-reversion and econometric research models."""

import math
from dataclasses import dataclass
from importlib import import_module
from statistics import mean, pstdev

from gold_silver_statarb.data.market import Pair


@dataclass(frozen=True, slots=True)
class Hedge:
    intercept: float
    beta: float

    def residual(self, x: float, y: float) -> float:
        return y - self.intercept - self.beta * x


def ols(x: list[float], y: list[float]) -> Hedge:
    """Fit y = intercept + beta*x; inputs are log prices or residuals."""
    if len(x) != len(y) or len(x) < 3 or not all(math.isfinite(v) for v in x + y):
        raise ValueError("invalid regression sample")
    xm, ym = mean(x), mean(y)
    variance = sum((v - xm) ** 2 for v in x)
    if variance <= 1e-12:
        raise ValueError("ill-conditioned regression")
    beta = sum((a - xm) * (b - ym) for a, b in zip(x, y, strict=True)) / variance
    return Hedge(ym - beta * xm, beta)


def log_prices(rows: list[Pair]) -> tuple[list[float], list[float]]:
    return [math.log(r.silver.mid) for r in rows], [math.log(r.gold.mid) for r in rows]


def trailing_z(value: float, history: list[float], window: int) -> float | None:
    """Standardize against prior values, excluding the current observation."""
    if window < 3:
        raise ValueError("window must be at least three")
    if len(history) < window:
        return None
    sample = history[-window:]
    sd = pstdev(sample)
    return (value - mean(sample)) / sd if sd > 1e-12 else None


def mean_reversion(residuals: list[float], dt: float = 1.0) -> dict[str, float | None]:
    """Exact AR(1)-to-OU transition mapping, conditional on 0 < phi < 1."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("positive finite time step required")
    fit = ols(residuals[:-1], residuals[1:])
    phi = fit.beta
    result: dict[str, float | None] = {
        "phi": phi,
        "mu": None,
        "kappa": None,
        "sigma": None,
        "half_life": None,
    }
    if 0 < phi < 1:
        kappa = -math.log(phi) / dt
        errors = [fit.residual(x, y) for x, y in zip(residuals[:-1], residuals[1:], strict=True)]
        result.update(
            mu=fit.intercept / (1 - phi),
            kappa=kappa,
            sigma=pstdev(errors) * math.sqrt(2 * kappa / (1 - phi * phi)),
            half_life=math.log(2) / kappa,
        )
    return result


@dataclass(slots=True)
class Kalman:
    """Two-state random-walk filter; intercept is centered at a fixed x anchor."""

    alpha: float
    beta: float
    anchor: float
    p00: float = 0.01
    p01: float = 0.0
    p11: float = 0.01
    q: float = 1e-6
    r: float = 2.5e-5

    @classmethod
    def from_fit(cls, fit: Hedge, anchor: float) -> "Kalman":
        return cls(fit.intercept + fit.beta * anchor, fit.beta, anchor)

    def step(self, x: float, y: float) -> tuple[float, float, float]:
        """Return prior innovation, prior predictive variance, and prior beta."""
        if not all(math.isfinite(v) for v in (x, y, self.q, self.r)):
            raise ValueError("nonfinite Kalman input")
        if self.q < 0 or self.r <= 0:
            raise ValueError("invalid covariance parameters")
        h = x - self.anchor
        a, b, c = self.p00 + self.q, self.p01, self.p11 + self.q
        innovation = y - self.alpha - self.beta * h
        u, v = a + b * h, b + c * h
        variance = u + h * v + self.r
        if variance <= 0 or not math.isfinite(variance):
            raise ValueError("invalid innovation variance")
        k0, k1 = u / variance, v / variance
        prior_beta = self.beta
        self.alpha += k0 * innovation
        self.beta += k1 * innovation
        # Joseph form: (I-KH) P (I-KH)' + K R K'.
        m00, m01 = 1 - k0, -k0 * h
        m10, m11 = -k1, 1 - k1 * h
        self.p00 = a * m00**2 + 2 * b * m00 * m01 + c * m01**2 + self.r * k0**2
        self.p11 = a * m10**2 + 2 * b * m10 * m11 + c * m11**2 + self.r * k1**2
        self.p01 = (
            a * m00 * m10 + b * (m00 * m11 + m01 * m10) + c * m01 * m11
            + self.r * k0 * k1
        )
        if min(self.p00, self.p11) < 0 or self.p00 * self.p11 - self.p01**2 < -1e-14:
            raise ValueError("invalid posterior covariance")
        return innovation, variance, prior_beta


def econometrics(x: list[float], y: list[float]) -> dict[str, object]:
    """Training-only ADF, KPSS, Engle-Granger, Johansen and conditional VECM."""
    if len(x) != len(y) or len(x) < 50:
        raise ValueError("at least fifty matched observations required")
    if not all(math.isfinite(v) for v in x + y):
        raise ValueError("nonfinite econometric inputs")
    tsa = import_module("statsmodels.tsa.stattools")
    vecm = import_module("statsmodels.tsa.vector_ar.vecm")
    np = import_module("numpy")

    def diagnostic(values: list[float]) -> dict[str, object]:
        adf = tsa.adfuller(values, regression="c", autolag="AIC")
        kpss = tsa.kpss(values, regression="c", nlags="auto")
        return {
            "adf_stat": float(adf[0]),
            "adf_p": float(adf[1]),
            "adf_lags": int(adf[2]),
            "adf_critical": adf[4],
            "kpss_stat": float(kpss[0]),
            "kpss_p": float(kpss[1]),
            "kpss_lags": int(kpss[2]),
            "kpss_critical": kpss[3],
        }

    def is_i1(level: dict[str, object], delta: dict[str, object]) -> bool:
        return (
            float(str(level["adf_p"])) >= 0.05
            and float(str(level["kpss_p"])) < 0.05
            and float(str(delta["adf_p"])) < 0.05
            and float(str(delta["kpss_p"])) >= 0.05
        )

    gx, gy = diagnostic(x), diagnostic(y)
    dx = diagnostic([b - a for a, b in zip(x[:-1], x[1:], strict=True)])
    dy = diagnostic([b - a for a, b in zip(y[:-1], y[1:], strict=True)])
    statistic, pvalue, critical = tsa.coint(y, x, trend="c", autolag="aic")
    matrix = np.column_stack((y, x))
    johansen = vecm.coint_johansen(matrix, det_order=0, k_ar_diff=1)
    rank = 0
    for trace, cutoff in zip(johansen.lr1, johansen.cvt[:, 1], strict=True):
        if trace <= cutoff:
            break
        rank += 1
    supported = bool(is_i1(gx, dx) and is_i1(gy, dy) and pvalue < 0.05 and rank == 1)
    ecm = None
    if supported:
        fitted = vecm.VECM(matrix, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
        ecm = {"alpha": fitted.alpha.tolist(), "beta": fitted.beta.tolist()}
    return {
        "silver_levels": gx,
        "gold_levels": gy,
        "silver_differences": dx,
        "gold_differences": dy,
        "engle_granger_stat": float(statistic),
        "engle_granger_p": float(pvalue),
        "engle_granger_critical": critical.tolist(),
        "johansen_trace": johansen.lr1.tolist(),
        "johansen_trace_critical": johansen.cvt.tolist(),
        "johansen_max_eigen": johansen.lr2.tolist(),
        "johansen_max_eigen_critical": johansen.cvm.tolist(),
        "johansen_rank_95": rank,
        "screen_passed": supported,
        "vecm": ecm,
        "assumptions": "constant; Johansen lag difference 1; conservative I(1) screen",
    }
