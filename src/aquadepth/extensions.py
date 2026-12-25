"""Salinity and chlorophyll from the same satellite inputs, checked against floats.

The reanalysis is what they learn from; the floats (Argo salinity, BGC-Argo chlorophyll) are what
they are judged by. Chlorophyll is scored as log10, the scale it was learnt on.
"""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import baselines, data, registry, targets
from modelmatch import evaluate as floats
from modelmatch import report
from oceandata import profiles
from oceandata.domain import load_domain

NAMES = ("salinity", "chlorophyll")


def model_file(name: str) -> str:
    return f"cnn_{name}_seed0.pt"


def load(name: str):
    """The trained reconstruction of this quantity, or None before it exists."""
    path = baselines.MODELS / model_file(name)
    if not path.exists():
        return None
    model = registry.load("cnn", path.name)
    return None if data.statistics_changed(model.settings.get("fitted_on")) else model


def train(name: str, log=print, **overrides):
    """Prepare the targets and fit the network on the training years, watching validation."""
    split = data.load_splits()
    wanted = data.training_years() + [split["validation"][0].year]
    done = targets.prepare(name, [y for y in wanted if y in data.cached_years()], log)
    years = [y for y in data.training_years() if y in done]
    if not years:
        raise RuntimeError(f"no prepared training year has {name}")
    model = registry.families()["cnn"](0, f"cnn_{name}", target=name, **overrides)
    cubes = model.cubes(years)
    validation = None
    if split["validation"][0].year in done:
        check = model.cubes([split["validation"][0].year])
        validation = (check, check.split_days("validation"))
    model.fit(cubes, cubes.days(), validation=validation, log=log)
    return model


def observed(name: str, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Float profiles of a split with their cell and day, and their values in the model's units."""
    if name == "salinity":
        samples = floats.argo_samples(split)
        return samples, profiles.salinities(samples) if len(samples) else np.empty((0, 15))
    samples = floats.argo_samples(split, sources=("bgc",))
    if not len(samples):
        return samples, np.empty((0, 15))
    values = samples[[f"chl{z}" for z in load_domain().depths_m]].to_numpy("float64")
    return samples, np.log10(np.maximum(values, targets.FLOOR))


def evaluate(name: str, model, split: str = "validation") -> pd.DataFrame:
    """Error at every depth against floats, next to the error of the climatology."""
    samples, values = observed(name, split)
    depths = load_domain().depths_m
    squares = np.zeros((3, len(depths)))  # model, climatology, model bias
    count = np.zeros(len(depths))
    if len(samples):
        cubes = model.cubes(sorted({int(y) for y in samples.year}))
        predict = model.predictor(cubes)
        for day, group in samples.groupby("day"):
            field = predict(np.datetime64(day, "D"))
            if field is None:
                continue
            rows, i, j = group.index.to_numpy(), group.i.to_numpy(), group.j.to_numpy()
            estimate = field[:, i, j].T
            usual = cubes.climatology([day])[0][:, i, j].T
            truth = values[rows]
            valid = np.isfinite(estimate) & np.isfinite(truth) & np.isfinite(usual)
            squares[0] += np.where(valid, (estimate - truth) ** 2, 0).sum(axis=0)
            squares[1] += np.where(valid, (usual - truth) ** 2, 0).sum(axis=0)
            squares[2] += np.where(valid, estimate - truth, 0).sum(axis=0)
            count += valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        table = pd.DataFrame({"depth": depths, "n": count.astype(int), "rmse": np.sqrt(squares[0] / count),
                              "bias": squares[2] / count, "rmse_climatology": np.sqrt(squares[1] / count),
                              "skill": 1 - squares[0] / squares[1]})
    return table


def write_report(tables: dict[str, pd.DataFrame], split: str, name: str = "extensions") -> None:
    units = {"salinity": "psu", "chlorophyll": "log10 mg/m³"}
    intro = (f"Written {date.today()}. Judged against {split} floats. "
             "Skill: 1 perfect, 0 no better than the climatology of the training years.")
    lines = ["# Salinity and chlorophyll reconstruction", "", intro]
    for quantity, table in tables.items():
        lines += ["", f"## {quantity.title()} ({units[quantity]})", ""]
        if not table.n.sum():
            lines.append("No float values to compare with yet.")
            continue
        lines += ["| Depth (m) | n | RMSE | Bias | Climatology RMSE | Skill |", "|---|---|---|---|---|---|"]
        lines += [f"| {r.depth} | {r.n} | {r.rmse:.3f} | {r.bias:+.3f} | {r.rmse_climatology:.3f} | {r.skill:.2f} |"
                  for r in table[table.n > 0].itertuples()]
    report.REPORTS.mkdir(exist_ok=True)
    (report.REPORTS / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
