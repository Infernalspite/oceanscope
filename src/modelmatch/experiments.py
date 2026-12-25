"""The experiments of Phase 5: train each variant, score it on the validation year, keep the record.

Results accumulate in `reports/experiments.csv`, one row per trained model. A variant that already
has a saved model is scored again, not retrained, so an interrupted study continues where it was.
"""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import data, registry
from aquadepth.finetune import finetune
from aquadepth.physics import Physics
from aquadepth.pretrain import pretrain
from aquadepth.train import depth_scale
from modelmatch import compare, evaluate, tracking
from oceandata.runner import ROOT

RESULTS = ROOT / "reports" / "experiments.csv"
SEEDS = (0, 1, 2)


def study_channels(drop: list[str] | None) -> list[str]:
    return [n for n in data.channel_names() if n not in (drop or [])]


def studies() -> dict[str, dict]:
    """The input studies: the listed variants, plus each input group removed in turn."""
    found = dict(data.config()["studies"])
    for group, members in data.config()["groups"].items():
        if group != "indices":
            found[f"without_{group}"] = {"drop": members}
    found["without_indices"] = {"blank_context": ["oni", "dmi"]}
    return found


def _record(row: dict) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    table = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
    if len(table):
        table = table[~((table.study == row["study"]) & (table.variant == row["variant"])
                        & (table.seed == row["seed"]))]
    pd.concat([table, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False, float_format="%.5f")


def score(model, require: list[str] | None = None, scoring_only: bool = False) -> dict:
    """Validation scores of one model against Argo."""
    samples = evaluate.argo_samples("validation", scoring_only=scoring_only)
    cubes = model.cubes(sorted(set(samples.year)))
    if require:
        days = set(cubes.having(cubes.days(require_target=False), require).tolist())
        samples = samples[[pd.Timestamp(d).date() in days for d in samples.day]].reset_index(drop=True)
    tables, samples = compare.run({"model": (model, cubes)}, samples=samples)
    out = {"profiles": len(samples)}
    for depth, key in (("50-200 m", "50_200"), ("0-1000 m", "all"), ("0 m", "surface")):
        for metric in ("rmse", "bias", "skill"):
            out[f"{metric}_{key}"] = compare.value(tables, "model", metric, depth)
    return out


def train_variant(study: str, variant: str, family: str, seed: int, drop: list[str] | None = None,
                  lags: list[int] | None = None, require: list[str] | None = None, overrides: dict | None = None,
                  physics: bool = False, pretrained: bool = False, force: bool = False, log=print) -> dict:
    """Train (unless already saved) and score one model; returns its row of the record."""
    overrides = dict(overrides or {})
    if lags:
        overrides["lags"] = lags
    model = registry.families()[family](seed, variant, **overrides)
    channels = study_channels(drop)
    if model.path().exists() and not force:
        model = registry.load(family, model.path().name)
    else:
        train = data.Cubes(data.training_years(), channels, tuple(model.settings["lags"]))
        days = train.split_days("train")
        if require:
            days = train.having(days, require)
        if not len(days):
            raise RuntimeError(f"{variant}: no training days with {require or 'any input'} yet")
        validation = data.Cubes([data.load_splits()["validation"][0].year], channels, train.lags)
        if pretrained:
            surface = data.Cubes(data.cached_years(), channels, train.lags)
            path = pretrain(surface, {**data.config(), "vit": model.settings},
                            path=model.path().with_suffix(".encoder"), seed=seed, log=log)
            model.settings["pretrained"] = str(path)
        if physics:
            model.settings["physics"] = True  # kept with the model, so that others can be trained the same way
        extra = Physics(train, depth_scale(train)) if physics else None
        log(f"{variant} seed {seed}: training on {len(days)} days")
        model.fit(train, days, (validation, validation.split_days("validation")), log=log, extra_loss=extra)
    row = {"study": study, "variant": variant, "family": family, "seed": seed, "file": model.path().name,
           "date": str(date.today()), **score(model, require)}
    _record(row)
    tracking.log_run(study, f"{variant}_seed{seed}", {"family": family, "seed": seed, "drop": drop,
                                                      "lags": lags, "physics": physics, "pretrained": pretrained},
                     {k: v for k, v in row.items() if isinstance(v, float)})
    return row


# ---------------------------------------------------------------- the studies
def experiment_1(seeds=SEEDS, **options) -> None:
    """CNN against CNN-ViT against pretrained CNN-ViT."""
    for seed in seeds:
        train_variant("experiment1", "cnn", "cnn", seed, **options)
        train_variant("experiment1", "vit", "vit", seed, **options)
        train_variant("experiment1", "vit_pretrained", "vit", seed, pretrained=True, **options)


def input_studies(family: str = "cnn", seeds=(0,), only: list[str] | None = None, **options) -> None:
    for seed in seeds:
        train_variant("inputs", f"{family}_all_inputs", family, seed, **options)
        for name, spec in studies().items():
            if only and name not in only:
                continue
            if "blank_context" in spec:
                continue  # handled by the conditioning study
            try:
                train_variant("inputs", f"{family}_{name}", family, seed, drop=spec.get("drop"),
                              lags=spec.get("lags"), require=spec.get("require"), **options)
            except RuntimeError as problem:
                print(f"skipped {name}: {problem}", flush=True)


def conditioning(seeds=SEEDS, **options) -> None:
    """With and without the monsoon, ONI and IOD modulation."""
    for seed in seeds:
        train_variant("conditioning", "vit_conditioned", "vit", seed, overrides={"conditioning": True}, **options)
        train_variant("conditioning", "vit_unconditioned", "vit", seed, overrides={"conditioning": False},
                      **options)


def physics_study(family: str = "vit", seeds=SEEDS, **options) -> None:
    for seed in seeds:
        train_variant("physics", f"{family}_plain", family, seed, **options)
        train_variant("physics", f"{family}_physics", family, seed, physics=True, **options)


def finetune_study(log=print) -> None:
    """Fine-tune the best model so far on training floats and score both on the same floats."""
    name, row = best()
    base = registry.load(row.family, row.file)
    tuned = finetune(base, log=log)
    for variant, model in ((f"{name}_before", base), (f"{name}_argo", tuned)):
        _record({"study": "finetune", "variant": variant, "family": row.family, "seed": int(row.seed),
                 "file": model.path().name if variant.endswith("_argo") else row.file, "date": str(date.today()),
                 **score(model)})


def best(metric: str = "rmse_all") -> tuple[str, pd.Series]:
    """The full-input model with the lowest validation error."""
    table = pd.read_csv(RESULTS)
    eligible = table[table.study.isin(["experiment1", "conditioning", "physics", "finetune"])
                     & ~table.variant.str.endswith("_before")]
    if eligible.empty:
        raise RuntimeError("no experiment has been run yet")
    row = eligible.loc[eligible[metric].astype(float).idxmin()]
    return row.variant, row


def freeze() -> str:
    """Make the best validated model the platform's default."""
    name, row = best()
    registry.set_default(row.family, row.file)
    return f"default model: {name} (seed {row.seed}), validation RMSE {row.rmse_all:.3f} °C over 0-1000 m"


def write_report() -> None:
    table = pd.read_csv(RESULTS)
    lines = ["# Experiments on the validation year (2021, against Argo)", "",
             "Mean over seeds, with the spread between seeds where there are several.", ""]
    for study, group in table.groupby("study", sort=False):
        header = "| Variant | Seeds | RMSE 50-200 m | RMSE 0-1000 m | Bias 0-1000 m | Skill 0-1000 m | Profiles |"
        lines += [f"## {study}", "", header, "|---|---|---|---|---|---|---|"]
        for variant, rows in group.groupby("variant", sort=False):
            def cell(key, rows=rows):
                values = rows[key].astype(float)
                spread = f" ± {values.std():.3f}" if len(values) > 1 else ""
                return f"{np.mean(values):.3f}{spread}"

            lines.append(f"| {variant} | {len(rows)} | {cell('rmse_50_200')} | {cell('rmse_all')} "
                         f"| {cell('bias_all')} | {cell('skill_all')} | {int(rows.profiles.max())} |")
        lines.append("")
    (RESULTS.parent / "experiments.md").write_text("\n".join(lines), encoding="utf-8")
