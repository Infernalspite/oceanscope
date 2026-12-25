"""Read just the project area of a NASA file, cut out on NASA's servers (OPeNDAP, DAP4)."""

import io

import numpy as np
import xarray as xr


def fetch(session, url: str, constraint: str) -> xr.Dataset:
    """One subset response, loaded with the stored integer values and attributes untouched."""
    response = session.get(f"{url}.dap.nc4", params={"dap4.ce": constraint}, timeout=900)
    response.raise_for_status()
    with xr.open_dataset(io.BytesIO(response.content), engine="h5netcdf", mask_and_scale=False, decode_times=False) as ds:
        loaded = ds.load()
    loaded.attrs["bytes_received"] = len(response.content)
    return loaded


def index_range(values, low: float, high: float) -> tuple[int, int]:
    """First and last index of an ascending or descending coordinate inside [low, high]."""
    inside = np.flatnonzero((values >= low) & (values <= high))
    if inside.size == 0:
        raise ValueError(f"nothing between {low} and {high}")
    return int(inside[0]), int(inside[-1])


def constraint(variables: dict, ranges: dict) -> str:
    """`variables` maps name -> dimension names; `ranges` maps dimension name -> (first, last)."""
    parts = []
    for name, dims in variables.items():
        slices = "".join(f"[{ranges[d][0]}:1:{ranges[d][1]}]" for d in dims)
        parts.append(f"/{name}{slices}")
    return ";".join(parts)
