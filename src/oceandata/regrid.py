"""Area-conservative regridding to the project grid, and depth interpolation.

Source tiles follow the storage blocks of the online datasets, so a project cell on a tile edge gets
part of its area from each neighbouring tile. Each tile therefore stores its own area-weighted mean
together with the sea area behind it, and tiles are combined exactly by weighting with that area.
"""

import numpy as np

from oceandata.domain import load_domain

# a project cell counts as sea when at least this fraction of it has source data
MIN_SEA_FRACTION = 0.5


def target_edges() -> tuple[np.ndarray, np.ndarray]:
    domain = load_domain()
    step = float(domain.lat[1] - domain.lat[0])
    lat = np.append(domain.lat - step / 2, domain.lat[-1] + step / 2)
    lon = np.append(domain.lon - step / 2, domain.lon[-1] + step / 2)
    return lat, lon


def snap(coords) -> np.ndarray:
    """Remove float32 noise from coordinates (all source grids lie on a 1/240 degree lattice)."""
    return np.round(np.asarray(coords, dtype="float64") * 240) / 240


def overlap(source, step: float, edges: np.ndarray, spherical: bool, lattice: int | None = 240) -> np.ndarray:
    """Weight of each source cell (column) within each target cell (row).

    Latitude weights use the difference of sines, so they are true areas on a sphere.
    """
    source = snap(source) if lattice else np.asarray(source, dtype="float64")
    low = np.maximum(source[None, :] - step / 2, edges[:-1, None])
    high = np.minimum(source[None, :] + step / 2, edges[1:, None])
    if spherical:
        weight = np.sin(np.radians(high)) - np.sin(np.radians(low))
    else:
        weight = high - low
    return np.where(high - low > 1e-9, weight, 0.0)


def cell_area(lat_edges: np.ndarray, lon_edges: np.ndarray) -> np.ndarray:
    return np.outer(np.diff(np.sin(np.radians(lat_edges))), np.diff(lon_edges))


def partial_mean(field: np.ndarray, weight_lat: np.ndarray, weight_lon: np.ndarray):
    """Area-weighted mean of `field` (..., lat, lon) on the target cells, ignoring missing values.

    Returns the mean and the source area that went into it. Both have shape (..., ty, tx).
    """
    valid = np.isfinite(field)
    filled = np.where(valid, field, 0.0)
    total = np.einsum("yj,...jk,xk->...yx", weight_lat, filled, weight_lon, optimize=True)
    area = np.einsum("yj,...jk,xk->...yx", weight_lat, valid.astype("float64"), weight_lon, optimize=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(area > 0, total / area, np.nan)
    return mean, area


def combine(totals: np.ndarray, areas: np.ndarray, full_area: np.ndarray) -> np.ndarray:
    """Final value of each cell from the summed (mean x area) and summed area of all tiles."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(areas >= MIN_SEA_FRACTION * full_area - 1e-12, totals / areas, np.nan)


def needed_levels(source_depth, target_depth) -> list[int]:
    """Indices of the source levels that interpolation to the target depths actually reads."""
    source = np.asarray(source_depth, dtype="float64")
    wanted = set()
    for depth in target_depth:
        if depth <= source[0]:
            wanted.add(0)
        elif depth <= source[-1]:
            below = int(np.searchsorted(source, depth))
            wanted.add(below)
            if source[below] != depth:
                wanted.add(below - 1)
    return sorted(wanted)


def to_depths(field: np.ndarray, source_depth, target_depth, axis: int = 1) -> np.ndarray:
    """Linear interpolation between the two bracketing levels.

    A target shallower than the first level takes the first level. Nothing is extrapolated downwards,
    and a missing neighbour (below the seafloor) gives a missing value rather than bridging the gap.
    """
    source = np.asarray(source_depth, dtype="float64")
    levels = []
    for depth in target_depth:
        if depth > source[-1]:
            shape = list(field.shape)
            del shape[axis]
            levels.append(np.full(shape, np.nan, dtype=field.dtype))
            continue
        below = min(max(int(np.searchsorted(source, depth)), 1), len(source) - 1)
        above = below - 1
        weight = float(np.clip((depth - source[above]) / (source[below] - source[above]), 0.0, 1.0))
        upper = np.take(field, above, axis=axis)
        if weight == 0.0:
            levels.append(upper)
        elif weight == 1.0:
            levels.append(np.take(field, below, axis=axis))
        else:
            levels.append(upper * (1 - weight) + np.take(field, below, axis=axis) * weight)
    return np.stack(levels, axis=axis)


def area_mean(field: np.ndarray, lat, lon, min_fraction: float = MIN_SEA_FRACTION,
              lattice: int | None = 240) -> np.ndarray:
    """Area-weighted mean of `field` (..., lat, lon) on the whole project grid.

    Cells with less than `min_fraction` of their area covered by values stay missing.
    """
    lat_edges, lon_edges = target_edges()
    lat, lon = np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64")
    steps = [float(np.median(np.abs(np.diff(c)))) for c in (lat, lon)]
    if lattice:
        steps = [float(snap(step)) for step in steps]
    weight_lat = overlap(lat, steps[0], lat_edges, spherical=True, lattice=lattice)
    weight_lon = overlap(lon, steps[1], lon_edges, spherical=False, lattice=lattice)
    mean, area = partial_mean(field, weight_lat, weight_lon)
    full = cell_area(lat_edges, lon_edges)
    return np.where(area >= min_fraction * full - 1e-12, mean, np.nan).astype("float32")


def cell_statistics(field: np.ndarray, lat, lon, lattice: int | None = 240) -> dict[str, np.ndarray]:
    """Mean, sub-grid spread and front strength (gradient per km) of a fine field (lat, lon)."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    mean = area_mean(field, lat, lon, lattice=lattice)
    square = area_mean(field.astype("float64") ** 2, lat, lon, lattice=lattice)
    spread = np.sqrt(np.clip(square - mean.astype("float64") ** 2, 0, None))
    km = 111.195
    step_lat = float(np.median(np.abs(np.diff(lat))))
    step_lon = float(np.median(np.abs(np.diff(lon))))
    north = np.gradient(field, axis=0) / (step_lat * km)
    east = np.gradient(field, axis=1) / (step_lon * km * np.cos(np.radians(lat))[:, None])
    front = area_mean(np.hypot(north, east), lat, lon, lattice=lattice)
    water = area_fraction(np.isfinite(field), lat, lon, lattice=lattice)
    return {"mean": mean, "std": spread.astype("float32"), "front": front, "water": water}


def area_fraction(valid: np.ndarray, lat, lon, lattice: int | None = 240) -> np.ndarray:
    """Share of each project cell's area where `valid` is true."""
    share = area_mean(valid.astype("float64"), lat, lon, min_fraction=0.0, lattice=lattice)
    lat_edges, lon_edges = target_edges()
    lat, lon = np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64")
    steps = [float(np.median(np.abs(np.diff(c)))) for c in (lat, lon)]
    weight_lat = overlap(lat, steps[0], lat_edges, spherical=True, lattice=lattice)
    weight_lon = overlap(lon, steps[1], lon_edges, spherical=False, lattice=lattice)
    covered = np.outer(weight_lat.sum(axis=1), weight_lon.sum(axis=1)) / cell_area(lat_edges, lon_edges)
    return np.nan_to_num(share * covered).astype("float32")
