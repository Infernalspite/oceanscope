"""Files a user brings into the viewer. They are read by the plug-in readers and kept under data/."""

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from oceandata import readers
from oceandata.domain import load_domain
from oceandata.runner import DATA

FOLDER = DATA / "uploads"
MAX_BYTES = 200 * 1024**2
ID = re.compile(r"[0-9a-f]{12}")


def _folder(upload_id: str) -> Path:
    if not ID.fullmatch(upload_id):
        raise KeyError("no such upload")
    path = FOLDER / upload_id
    if not (path / "meta.json").exists():
        raise KeyError("no such upload")
    return path


def _describe(found: readers.Upload) -> dict:
    if found.kind == "grid":
        ds = found.grid
        times = [str(t)[:10] for t in ds.time.values] if "time" in ds.coords else []
        depths = [float(z) for z in ds.depth.values] if "depth" in ds.coords else []
        return {"variables": {str(n): {"units": str(v.attrs.get("units", "")), "depth": "depth" in v.dims}
                              for n, v in ds.data_vars.items()},
                "times": times, "depths": depths,
                "bounds": [float(ds.lat.min()), float(ds.lat.max()), float(ds.lon.min()), float(ds.lon.max())]}
    table = found.profiles
    measured = [c for c in table.columns if c not in ("lat", "lon", "depth", "time", "platform")]
    return {"variables": {str(c): {"units": "", "depth": True} for c in measured}, "rows": len(table),
            "platforms": int(table.platform.nunique()),
            "bounds": [float(table.lat.min()), float(table.lat.max()), float(table.lon.min()),
                       float(table.lon.max())]}


def save(name: str, content: bytes) -> dict:
    """Check, store and describe a new file. ValueError explains what is wrong with it."""
    if not content:
        raise ValueError("the file is empty")
    if len(content) > MAX_BYTES:
        raise ValueError(f"files up to {MAX_BYTES // 1024**2} MB are accepted")
    reader = readers.reader_for(name)
    upload_id = uuid.uuid4().hex[:12]
    folder = FOLDER / upload_id
    folder.mkdir(parents=True, exist_ok=True)
    # only the suffix of the given name is used on disk
    path = folder / f"file{Path(name).suffix.lower()}"
    path.write_bytes(content)
    try:
        found = reader.read(path)
        meta = {"id": upload_id, "name": Path(name).name[:200], "file": path.name, "kind": found.kind,
                "notes": found.notes, "added": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}", **_describe(found)}
    except Exception as error:  # noqa: BLE001 - whatever a reader raises is told to the sender
        path.unlink(missing_ok=True)
        folder.rmdir()
        raise ValueError(f"could not read the file: {error}") from None
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def listing() -> list[dict]:
    if not FOLDER.exists():
        return []
    found = [json.loads(p.read_text(encoding="utf-8")) for p in FOLDER.glob("*/meta.json")]
    return sorted(found, key=lambda m: m["added"], reverse=True)


def read(upload_id: str) -> tuple[dict, readers.Upload]:
    folder = _folder(upload_id)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    path = folder / meta["file"]
    return meta, readers.reader_for(path.name).read(path)


def grid_field(upload_id: str, variable: str, time: int = 0, depth: int = 0) -> np.ndarray:
    """One level of an uploaded grid on the project grid (nearest neighbour), NaN outside the upload."""
    _, found = read(upload_id)
    if found.kind != "grid" or variable not in found.grid:
        raise KeyError(f"no grid variable {variable!r}")
    values = found.grid[variable]
    for dim, index in (("time", time), ("depth", depth)):
        if dim in values.dims:
            values = values.isel({dim: min(max(index, 0), values.sizes[dim] - 1)})
    domain = load_domain()
    out = np.full((domain.lat.size, domain.lon.size), np.nan, "float32")
    picks = []
    for axis, wanted in (("lat", domain.lat), ("lon", domain.lon)):
        points = values[axis].values.astype("float64")
        nearest = np.abs(points[None, :] - wanted[:, None]).argmin(axis=1)
        spacing = np.median(np.diff(points)) if points.size > 1 else 0.25
        picks.append((nearest, np.abs(points[nearest] - wanted) <= max(spacing, 0.25)))
    (rows, row_ok), (columns, column_ok) = picks
    data = values.values.astype("float32")
    out[np.ix_(row_ok, column_ok)] = data[np.ix_(rows[row_ok], columns[column_ok])]
    return out


def profiles_of(upload_id: str, limit: int = 2000) -> list[dict]:
    """The uploaded profiles, one entry per platform and time, with their values by depth."""
    meta, found = read(upload_id)
    if found.kind != "profiles":
        raise KeyError("this upload is a grid, not profiles")
    table = found.profiles.sort_values("depth")
    measured = list(meta["variables"])
    out = []
    for (platform, moment), group in table.groupby(["platform", "time"], dropna=False):
        clean = lambda s: [None if not np.isfinite(v) else round(float(v), 4) for v in s]
        out.append({"platform": str(platform), "time": None if pd.isna(moment) else str(moment)[:19],
                    "lat": float(group.lat.iloc[0]), "lon": float(group.lon.iloc[0]),
                    "depths": clean(group.depth), "values": {m: clean(group[m]) for m in measured}})
        if len(out) >= limit:
            break
    return out
