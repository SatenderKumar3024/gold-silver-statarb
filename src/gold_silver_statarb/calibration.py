"""Multi-seed synthetic calibration; negative and failed trials are retained."""

from datetime import timedelta
from importlib.util import find_spec

from gold_silver_statarb.data.market import synchronize, synthetic_quotes
from gold_silver_statarb.models import econometrics, log_prices


def calibration_study(seeds: tuple[int, ...] = (7, 19, 42, 81)) -> dict[str, object]:
    """Nominal rejection counts, not evidence about actual precious-metal prices."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("distinct calibration seeds required")
    if find_spec("statsmodels") is None:
        return {"status": "unavailable", "reason": "optional statistical dependency absent"}
    trials: list[dict[str, object]] = []
    for scenario in ("cointegrated", "independent", "correlated", "break"):
        for seed in seeds:
            rows = synchronize(synthetic_quotes(300, seed, scenario), timedelta(0))
            x, y = log_prices(rows)
            try:
                result = econometrics(x, y)
                pvalue = float(str(result["engle_granger_p"]))
                trials.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "engle_granger_p": pvalue,
                        "nominal_rejection": pvalue < 0.05,
                        "conservative_screen": result["screen_passed"],
                        "status": "completed",
                    }
                )
            except (ValueError, ArithmeticError) as exc:
                trials.append(
                    {"scenario": scenario, "seed": seed, "status": type(exc).__name__}
                )
    counts = {}
    for scenario in ("cointegrated", "independent", "correlated", "break"):
        subset = [t for t in trials if t["scenario"] == scenario]
        counts[scenario] = {
            "attempted": len(subset),
            "completed": sum(t["status"] == "completed" for t in subset),
            "nominal_rejections": sum(t.get("nominal_rejection") is True for t in subset),
            "conservative_passes": sum(t.get("conservative_screen") is True for t in subset),
        }
    return {
        "status": "completed",
        "trials": trials,
        "counts": counts,
        "limitation": "Small Monte Carlo sample; nominal rates are imprecise.",
    }
