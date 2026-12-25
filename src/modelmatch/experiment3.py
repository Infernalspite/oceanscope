"""Experiment 3: are the uncertainty intervals honest, and does a wide one mean a large error?"""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import data, registry, uncertainty
from modelmatch import report, tracking


def member_models(family: str, variant: str, count: int, log=print) -> list:
    """Train (or load) `count` models that differ only in their random start."""
    members = []
    for seed in range(count):
        model = registry.families()[family](seed, variant)
        if model.path().exists():
            members.append(registry.load(family, model.path().name))
            continue
        members.append(_train(model, log))
    return members


def _train(model, log):
    lags = tuple(model.settings["lags"])
    train = data.Cubes(data.training_years(), None, lags)
    validation = data.Cubes([data.load_splits()["validation"][0].year], None, lags)
    log(f"training {model.variant} seed {model.seed}")
    return model.fit(train, train.split_days("train"), (validation, validation.split_days("validation")), log=log)


def build_methods(family: str = "cnn", variant: str | None = None, log=print) -> dict:
    """The three methods, training whatever does not exist yet."""
    settings = data.config()["uncertainty"]
    variant = variant or family
    members = member_models(family, variant, settings["members"], log)
    with_dropout = registry.families()[family](0, f"{variant}_dropout", dropout=0.1)
    with_quantiles = registry.families()[family](0, f"{variant}_quantiles", quantiles=settings["quantiles"])
    others = []
    for model in (with_dropout, with_quantiles):
        others.append(registry.load(family, model.path().name) if model.path().exists() else _train(model, log))
    return {"ensemble": uncertainty.Ensemble(members),
            "dropout": uncertainty.MonteCarloDropout(others[0], settings["dropout_passes"]),
            "quantiles": uncertainty.Quantiles(others[1])}


def _plot(curves: dict[str, pd.DataFrame], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 5))
    for name, curve in curves.items():
        axis.plot(curve.predicted_half_width, curve.error_90th, marker="o", label=name)
    limit = max(max(c.predicted_half_width.max(), c.error_90th.max()) for c in curves.values())
    axis.plot([0, limit], [0, limit], color="gray", linestyle="--", label="ideal")
    axis.set_xlabel("predicted 90% half-width (°C)")
    axis.set_ylabel("90th percentile of the actual error (°C)")
    axis.set_title("Experiment 3: predicted uncertainty against actual error")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def run(methods: dict, family: str, log=print) -> str:
    """Calibrate on the calibration year, check on the validation year, keep the sharpest honest one."""
    settings = data.config()["uncertainty"]
    calibration_floats = uncertainty.float_samples("calibration")
    held_out = uncertainty.float_samples("validation")
    if calibration_floats.empty or held_out.empty:
        raise RuntimeError("floats of the calibration and validation years are needed")
    results, curves, calibrations = {}, {}, {}
    for name, method in methods.items():
        log(f"{name}: predicting at {len(calibration_floats):,} calibration and {len(held_out):,} held-out profiles")
        fit_on = uncertainty.at_floats(method, calibration_floats)
        check = uncertainty.at_floats(method, held_out)
        calibration = uncertainty.calibrate(fit_on, method.mode, settings["coverage"])
        adjusted = uncertainty.apply(check, calibration, method.mode)
        before = uncertainty.coverage_table(check)
        after = uncertainty.coverage_table(adjusted)
        curve = uncertainty.reliability(adjusted)
        agreement = float(pd.Series(np.abs(adjusted.observed - adjusted.centre)).corr(
            adjusted.high - adjusted.low, method="spearman"))
        results[name] = {"before": before, "after": after, "spearman": agreement,
                         "rmse": float(np.sqrt(np.mean((adjusted.observed - adjusted.centre) ** 2)))}
        curves[name], calibrations[name] = curve, calibration

    overall = {name: r["after"].iloc[0] for name, r in results.items()}
    honest = [name for name, row in overall.items() if 0.85 <= row.coverage <= 0.95]
    chosen = min(honest, key=lambda n: overall[n].width) if honest else min(
        overall, key=lambda n: abs(overall[n].coverage - settings["coverage"]))
    members = methods[chosen].members if chosen == "ensemble" else [methods[chosen].model]
    uncertainty.save(chosen, methods[chosen].mode, calibrations[chosen], [m.path().name for m in members], family)

    lines = ["# Experiment 3: uncertainty", "", f"Written {date.today()}.", "",
             "Calibrated on 2022 floats, checked on 2021 floats, which calibration never saw.", "",
             ("| Method | Coverage before | Coverage after | Mean width (°C) | Error-width rank correlation "
             "| RMSE (°C) |"), "|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['before'].iloc[0].coverage:.3f} | {r['after'].iloc[0].coverage:.3f} "
                     f"| {r['after'].iloc[0].width:.3f} | {r['spearman']:.3f} | {r['rmse']:.3f} |")
    gate = 0.85 <= overall[chosen].coverage <= 0.95
    lines += ["", (f"Default: **{chosen}**. Gate (90% intervals cover 85-95% of held-out observations): "
              f"**{'passed' if gate else 'not passed'}** at {100 * overall[chosen].coverage:.1f}%."), "",
              "![reliability](figures/experiment3.png)", ""]
    for name, r in results.items():
        lines += [f"## {name}: coverage by depth and basin", "", "| Group | Values | Coverage | Width (°C) |",
                  "|---|---|---|---|"]
        lines += [f"| {row.group} | {int(row.n):,} | {row.coverage:.3f} | {row.width:.3f} |"
                  for row in r["after"].itertuples()]
        lines.append("")
        tracking.log_run("experiment3", name, {"family": family},
                         {"coverage": r["after"].iloc[0].coverage, "width": r["after"].iloc[0].width})
    folder = report.REPORTS
    folder.mkdir(exist_ok=True)
    (folder / "experiment3.md").write_text("\n".join(lines), encoding="utf-8")
    _plot(curves, folder / "figures" / "experiment3.png")
    return f"uncertainty: {chosen}, held-out coverage {overall[chosen].coverage:.3f} (gate {'passed' if gate else 'not passed'})"
