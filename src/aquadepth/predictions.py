"""A model's temperature fields, computed once and kept.

A stored field is reused only while both the model weights and the inputs of that year are the ones
it was made from.
"""

import hashlib

import numpy as np

from aquadepth import data
from aquadepth.train import file_state
from oceandata.runner import DATA

FOLDER = DATA / "predictions"


def stamp(model, year: int) -> str:
    # of the weights actually held: the file may have been replaced since a long-running service read it
    state = getattr(model, "loaded_state", None) or file_state(model.path())
    meta = data.CACHE / f"year_{year}.json"
    state += meta.read_text(encoding="utf-8") if meta.exists() else ""
    quantity = getattr(model, "settings", {}).get("target")
    if quantity:  # its own climatology is part of what the field is made from
        from aquadepth import targets

        path = targets.stats_path(quantity)
        state += str(path.stat().st_mtime_ns) if path.exists() else ""
    return hashlib.sha256(state.encode()).hexdigest()[:10]


def temperature(model, day) -> np.ndarray | None:
    """(depth, lat, lon) predicted temperature of one day, or None when there is no input for it."""
    day = np.datetime64(day, "D")
    year = int(str(day)[:4])
    name = f"{str(day).replace('-', '')}_{stamp(model, year)}.npz"
    stored = FOLDER / f"{model.variant}_seed{getattr(model, 'seed', 0)}" / name
    if stored.exists():
        with np.load(stored) as found:
            return found["temperature"]
    try:
        cubes = model.cubes([year])
    except RuntimeError:
        return None
    field = model.predictor(cubes)(day)
    if field is None:
        return None
    stored.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stored, temperature=field.astype("float32"))
    return field
