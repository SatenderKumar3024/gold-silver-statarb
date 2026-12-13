"""Trailing market diagnostics and forward-only Gaussian regime probabilities."""

import math
from dataclasses import dataclass
from importlib import import_module
from statistics import correlation, mean, pstdev

from gold_silver_statarb.data.market import Pair


def features(rows: list[Pair], window: int = 20) -> list[dict[str, float | None]]:
    """Returns and trailing correlation; invalid/stale observations break windows."""
    if window < 3:
        raise ValueError("window too short")
    gr: list[float] = []
    sr: list[float] = []
    result = []
    for i, row in enumerate(rows):
        gold_return = silver_return = None
        if i and row.eligible and rows[i - 1].eligible:
            gold_return = math.log(row.gold.mid / rows[i - 1].gold.mid)
            silver_return = math.log(row.silver.mid / rows[i - 1].silver.mid)
            gr.append(gold_return)
            sr.append(silver_return)
        else:
            gr.clear()
            sr.clear()
        g, s = gr[-window:], sr[-window:]
        corr = vol = None
        if len(g) == window:
            vol = pstdev(g)
            if vol > 1e-12 and pstdev(s) > 1e-12:
                corr = correlation(g, s)
        result.append(
            {
                "ratio": row.gold.mid / row.silver.mid,
                "gold_log_return": gold_return,
                "silver_log_return": silver_return,
                "gold_simple_return": math.expm1(gold_return) if gold_return is not None else None,
                "silver_simple_return": math.expm1(silver_return)
                if silver_return is not None
                else None,
                "correlation": corr,
                "gold_volatility": vol,
                "silver_volatility": pstdev(s) if len(s) == window else None,
            }
        )
    return result


@dataclass(frozen=True, slots=True)
class GaussianRegime:
    means: tuple[float, float]
    variances: tuple[float, float]
    transition: tuple[tuple[float, float], tuple[float, float]]
    initial: tuple[float, float]

    def filter(
        self, values: list[float], prior: tuple[float, float] | None = None
    ) -> list[tuple[float, float]]:
        """Filter observations without backward smoothing or future decoding."""
        previous = prior
        output = []
        for value in values:
            if not math.isfinite(value):
                raise ValueError("nonfinite regime feature")
            weights = (
                self.initial
                if previous is None
                else tuple(
                    sum(previous[i] * self.transition[i][j] for i in range(2))
                    for j in range(2)
                )
            )
            likelihoods = [
                math.log(max(weights[j], 1e-300))
                - 0.5 * math.log(self.variances[j])
                - 0.5 * (value - self.means[j]) ** 2 / self.variances[j]
                for j in range(2)
            ]
            maximum = max(likelihoods)
            a, b = (math.exp(v - maximum) for v in likelihoods)
            previous = (a / (a + b), b / (a + b))
            output.append(previous)
        return output


def fit_regimes(training: list[float]) -> tuple[GaussianRegime, float, float]:
    """Fit a 2-state Gaussian HMM using training-only scaling and three starts."""
    if len(training) < 50 or not all(math.isfinite(v) for v in training):
        raise ValueError("insufficient finite training features")
    center, scale = mean(training), pstdev(training)
    if scale <= 1e-12:
        raise ValueError("constant training features")
    np = import_module("numpy")
    hmm = import_module("hmmlearn.hmm")
    data = np.asarray([(v - center) / scale for v in training]).reshape(-1, 1)
    best = None
    best_score = -math.inf
    for seed in (7, 19, 42):
        model = hmm.GaussianHMM(
            n_components=2, covariance_type="diag", n_iter=200, tol=1e-4, random_state=seed
        )
        model.fit(data)
        history = list(model.monitor_.history)
        score = float(model.score(data))
        if (
            len(history) > 1
            and -1e-6 <= history[-1] - history[-2] < 1e-4
            and math.isfinite(score)
            and score > best_score
        ):
            best, best_score = model, score
    if best is None:
        raise ValueError("no converged finite HMM fit")
    # Order labels by fitted variance; state 1 is the high-variance state.
    order = sorted(range(2), key=lambda i: float(best.covars_[i, 0, 0]))
    a, b = order
    regime = GaussianRegime(
        (float(best.means_[a, 0]), float(best.means_[b, 0])),
        (float(best.covars_[a, 0, 0]), float(best.covars_[b, 0, 0])),
        (
            (float(best.transmat_[a, a]), float(best.transmat_[a, b])),
            (float(best.transmat_[b, a]), float(best.transmat_[b, b])),
        ),
        (float(best.startprob_[a]), float(best.startprob_[b])),
    )
    return regime, center, scale
