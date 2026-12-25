"""Experiment 3: are the uncertainty intervals honest, and does a wide one mean a large error?"""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import data, registry, uncertainty
from aquadepth.finetune import finetune
from aquadepth.physics import Physics
from aquadepth.pretrain import pretrain
from aquadepth.train import depth_scale
from modelmatch import report, tracking


def in_use(family: str, variant: str | None = None):
    """The default model, when the uncertainty is being built for it."""
    model = registry.default_model()
    if model is None or model.name != family or (variant and variant != model.variant):
        return None
    return model


def member(family: str, name: str, seed: int, like=None, log=print, **overrides):
    """The model `<name>` with this random start; if it does not exist, trained the way `like` was."""
    finetuned = bool(like is not None and like.settings.get("finetuned"))
    final = registry.families()[family](seed, f"{name}_argo" if finetuned else name)
    if final.path().exists():
        return registry.load(family, final.path().name)
    model = registry.families()[family](seed, name, **overrides)
    if model.path().exists():
        model = registry.load(family, model.path().name)
    else:
        recipe = {} if like is None else {k: v for k, v in like.settings.items() if k != "finetuned"}
        model.settings = model.settings | recipe | overrides
        _train(model, None if like is None else like.channels, log)
    return finetune(model, log=log) if finetuned else model


def _train(model, channels, log):
    lags = tuple(model.settings["lags"])
    train = data.Cubes(data.training_years(), channels, lags)
    validation = data.Cubes([data.load_splits()["validation"][0].year], channels, lags)
    if model.settings.get("pretrained"):  # every random start gets a pretrained encoder of its own
        surface = data.Cubes(data.cached_years(), channels, lags)
        model.settings["pretrained"] = str(pretrain(surface, {**data.config(), "vit": model.settings},
                                                    path=model.path().with_suffix(".encoder"), seed=model.seed,
                                                    log=log))
    extra = Physics(train, depth_scale(train)) if model.settings.get("physics") else None
    log(f"training {model.variant} seed {model.seed}")
    return model.fit(train, train.split_days("train"), (validation, validation.split_days("validation")), log=log,
                     extra_loss=extra)


def build_methods(family: str = "cnn", variant: str | None = None, log=print) -> dict:
    """The three methods for the model in use, training whatever does not exist yet."""
    settings = data.config()["uncertainty"]
    like = in_use(family, variant)
    name = variant or family
    if like is not None:  # fine-tuned members are built as their base, then fine-tuned
        name = like.variant.removesuffix("_argo") if like.settings.get("finetuned") else like.variant
    members = [member(family, name, seed, like, log) for seed in range(settings["members"])]
    with_dropout = member(family, f"{name}_dropout", 0, like, log, dropout=0.1)
    with_quantiles = member(family, f"{name}_quantiles", 0, like, log, quantiles=settings["quantiles"])
    return {"ensemble": uncertainty.Ensemble(members),
            "dropout": uncertainty.MonteCarloDropout(with_dropout, settings["dropout_passes"]),
            "quantiles": uncertainty.Quantiles(with_quantiles)}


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
