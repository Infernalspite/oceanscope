"""Explanations of the served model for one position on one day, for the platform."""

import threading

import pandas as pd

from aquadepth import correction
from explain import attention, attribution
from modelmatch import report

LOCK = threading.Lock()  # one explanation at a time: each one needs the graphics card


def cubes_for(model, day):
    """The inputs of the day's year; RuntimeError if they have not been prepared."""
    return model.cubes([int(str(day)[:4])])


def point(model, day, i: int, j: int, depth_index: int) -> dict:
    with LOCK:
        asked = attribution.Point(model, cubes_for(model, day), day, i, j, depth_index)
        return attribution.explain(asked)


def looked_at(model, day, i: int, j: int) -> dict:
    """Where the networks drew information from: the basin (transformer) and the floats (graph)."""
    with LOCK:
        basin = attention.basin_attention(model, cubes_for(model, day), day, i, j) if model.name == "vit" else None
        floats = attention.float_attention_at(model, correction.load_choice(), correction.stored_residuals(model),
                                              day, i, j)
    return {"basin": basin, "floats": floats}


def embedding_points() -> list[dict]:
    """The embedding explorer's points, written by scripts/explain.py."""
    path = report.REPORTS / "embedding.csv"
    return pd.read_csv(path).to_dict("records") if path.exists() else []
