"""Download jobs for Copernicus Marine, read straight from the cloud stores."""

import logging
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from oceandata import regrid
from oceandata.domain import load_domain
from oceandata.runner import DATA, ROOT, Job
from oceandata.tiles import Axis, time_blocks

# one line per request from the toolbox would bury the job log
logging.getLogger("copernicusmarine").setLevel(logging.WARNING)

# 16-bit packing: (scale, offset) per variable. Precision is half the scale.
PACKING = {
    "thetao": (0.001, 20.0),
    "to": (0.001, 20.0),
    "so": (0.001, 30.0),
    "sos": (0.001, 30.0),
    "uo": (0.0002, 0.0),
    "vo": (0.0002, 0.0),
    "zos": (0.0002, 0.0),
    "mlotst": (0.2, 3000.0),
    "o2": (0.02, 300.0),
    "no3": (0.002, 60.0),
    "analysed_sst": (0.01, 300.0),
    "analysis_error": (0.01, 0.0),
    "sla": (0.0001, 0.0),
    "adt": (0.0001, 0.0),
    "ugos": (0.0002, 0.0),
    "vgos": (0.0002, 0.0),
    "eastward_wind": (0.002, 0.0),
    "northward_wind": (0.002, 0.0),
    "wind_speed": (0.002, 60.0),
}


def encoding(name: str) -> dict:
    """Compressed storage. Chlorophyll spans orders of magnitude, so it stays floating point."""
    base = {"zlib": True, "complevel": 4}
    if name not in PACKING:
        return {**base, "dtype": "float32"}
    scale, offset = PACKING[name]
    return {**base, "dtype": "int16", "scale_factor": scale, "add_offset": offset, "_FillValue": -32767}


def write(ds: xr.Dataset, path: Path) -> None:
    ds.to_netcdf(path, engine="netcdf4", encoding={name: encoding(name) for name in ds.data_vars if name != "area"})


@cache
def layout(dataset_id: str) -> dict:
    """Start, step and block length of each coordinate in the time-series store."""
    import copernicusmarine

    catalogue = copernicusmarine.describe(dataset_id=dataset_id, disable_progress_bar=True)
    for product in catalogue.products:
        for dataset in product.datasets:
            for version in dataset.versions:
                for part in version.parts:
                    for service in part.services:
                        if service.service_name == "arco-time-series":
                            return {c.coordinate_id: c for c in service.variables[0].coordinates}
    raise LookupError(f"no time-series store for {dataset_id}")


def _day(milliseconds: float) -> date:
    return datetime.fromtimestamp(milliseconds / 1000, tz=UTC).date()


def _axis(coordinate) -> Axis:
    step = float(coordinate.step)
    step = 1 / 12 if abs(step - 1 / 12) < 1e-6 else round(step, 6)
    return Axis(float(regrid.snap(coordinate.minimum_value)), step, int(coordinate.chunking_length))


def _open(product: dict, lat: tuple, lon: tuple, first: date, last: date, step: float) -> xr.Dataset:
    import copernicusmarine

    depth = product.get("depth")
    extra = {"minimum_depth": depth[0], "maximum_depth": depth[1]} if depth else {}
    return copernicusmarine.open_dataset(
        dataset_id=product["dataset"],
        variables=product["variables"],
        minimum_latitude=lat[0] - step / 4,
        maximum_latitude=lat[1] + step / 4,
        minimum_longitude=lon[0] - step / 4,
        maximum_longitude=lon[1] + step / 4,
        start_datetime=f"{first}T00:00:00",
        end_datetime=f"{last}T23:59:59",
        service="arco-time-series",
        **extra,
    )


def _grid_tile(product: dict, ds: xr.Dataset, steps: tuple) -> xr.Dataset:
    """Turn one source tile into area-weighted means on the project cells it touches."""
    lat_edges, lon_edges = regrid.target_edges()
    weight_lat = regrid.overlap(ds.latitude.values, steps[0], lat_edges, spherical=True)
    weight_lon = regrid.overlap(ds.longitude.values, steps[1], lon_edges, spherical=False)
    rows = np.flatnonzero(weight_lat.sum(axis=1))
    columns = np.flatnonzero(weight_lon.sum(axis=1))
    weight_lat, weight_lon = weight_lat[rows], weight_lon[columns]

    domain = load_domain()
    coords = {"time": ds.time.values, "lat": domain.lat[rows], "lon": domain.lon[columns]}
    result = xr.Dataset()
    areas = []
    for name in product["variables"]:
        field = ds[name].values.astype("float32")
        dims = ("time", "lat", "lon")
        if "depth" in ds[name].dims:
            field = regrid.to_depths(field, ds.depth.values, domain.depths_m)
            coords["depth"] = np.asarray(domain.depths_m, dtype="float32")
            dims = ("time", "depth", "lat", "lon")
        mean, _ = regrid.partial_mean(field, weight_lat, weight_lon)
        result[name] = (dims, mean.astype("float32"))
        # the sea mask of a model field does not change with time, so one copy of the area is enough
        valid = np.isfinite(field)
        if not (valid == valid[:1]).all():
            raise ValueError(f"{name}: missing values change with time, one area per file is not enough")
        _, area = regrid.partial_mean(field[:1], weight_lat, weight_lon)
        areas.append(area[0])
        area_dims = dims[1:]
    if any(not np.array_equal(areas[0], other) for other in areas[1:]):
        raise ValueError("variables in one product must share a sea mask")
    result["area"] = (area_dims, areas[0])
    return result.assign_coords(coords)


def _native_tile(product: dict, ds: xr.Dataset) -> xr.Dataset:
    keep = ds[product["variables"]]
    for name in keep.data_vars:
        keep[name] = keep[name].astype("float32")
        keep[name].encoding = {}
    return keep


def _daily_tile(product: dict, ds: xr.Dataset) -> xr.Dataset:
    """Daily means of hourly winds, plus mean speed (which the mean vector cannot give)."""
    u, v = (ds[name].astype("float32") for name in product["variables"])
    hourly = xr.Dataset({"eastward_wind": u, "northward_wind": v, "wind_speed": np.hypot(u, v)})
    daily = hourly.resample(time="1D").mean()
    for name in daily.data_vars:
        daily[name].encoding = {}
    return daily


def _job(source: str, product: dict, lat: tuple, lon: tuple, first: date, last: date, steps: tuple, priority: int) -> Job:
    folder = DATA / ("grid025" if product["mode"] == "grid" else "raw") / source
    target = folder / f"{first:%Y%m%d}_{last:%Y%m%d}" / f"lat{lat[0]:+07.2f}_lon{lon[0]:07.2f}.nc"

    def run(path: Path) -> None:
        ds = _open(product, lat, lon, first, last, min(steps))
        if product["mode"] == "grid" and "depth" in ds.dims:
            # each level is stored separately, so levels that are not read are never downloaded
            ds = ds.isel(depth=regrid.needed_levels(ds.depth.values, load_domain().depths_m))
        ds = ds.load()
        if not all(ds.sizes.values()):
            raise ValueError("the request returned no data")
        if product["mode"] == "grid":
            write(_grid_tile(product, ds, steps), path)
        elif product["mode"] == "daily":
            write(_daily_tile(product, ds), path)
        else:
            write(_native_tile(product, ds), path)

    return Job(source, target, run, priority)


def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "products.yaml").read_text(encoding="utf-8"))


def jobs(only: list[str] | None = None) -> list[Job]:
    config = load_config()
    lat_edges, lon_edges = regrid.target_edges()
    result = []
    for source, product in config["copernicus"].items():
        if only and source not in only:
            continue
        coords = layout(product["dataset"])
        lat_axis, lon_axis, time_axis = _axis(coords["latitude"]), _axis(coords["longitude"]), coords["time"]
        hours_per_day = round(86_400_000 / float(time_axis.step))
        block_days = int(time_axis.chunking_length) // hours_per_day
        first, last = product["period"]
        blocks = time_blocks(_day(time_axis.minimum_value), block_days, first, last)
        for start, end in blocks:
            priority = product["priority"] + (0 if end >= config["core_from"] else 10)
            for lat in lat_axis.tiles(lat_edges[0], lat_edges[-1], product["blocks"][0]):
                for lon in lon_axis.tiles(lon_edges[0], lon_edges[-1], product["blocks"][1]):
                    result.append(
                        _job(source, product, lat, lon, start, end, (lat_axis.step, lon_axis.step), priority)
                    )
    # newest blocks first within a priority: the training and test years are the most urgent
    return sorted(result, key=lambda j: (j.priority, -int(j.target.parent.name[:8])))


def input_jobs(only: list[str] | None = None) -> list[Job]:
    """The satellite inputs of the training years, under their own provider so they are not queued
    behind the whole reanalysis record. The same files as in `jobs`, in a different order."""
    result = []
    for job in jobs(only or ["ostia", "duacs"]):
        first, last = job.target.parent.name.split("_")
        if int(last[:4]) < 2010:
            continue
        job.priority = 1 if int(first[:4]) <= 2021 and int(last[:4]) >= 2016 else 2 if int(first[:4]) < 2016 else 3
        result.append(job)
    return sorted(result, key=lambda j: j.priority)


def _months(first: date, last: date) -> list[tuple[date, date]]:
    result, start = [], first.replace(day=1)
    while start <= last:
        following = date(start.year + start.month // 12, start.month % 12 + 1, 1)
        result.append((max(start, first), min(following - timedelta(days=1), last)))
        start = following
    return result


def _subset(dataset: str, variables: list[str], path: Path, **window) -> None:
    """The project area of a dataset, at its own resolution, straight into a file."""
    import copernicusmarine

    lat_edges, lon_edges = regrid.target_edges()
    ds = copernicusmarine.open_dataset(
        dataset_id=dataset, variables=variables,
        minimum_latitude=float(lat_edges[0]), maximum_latitude=float(lat_edges[-1]),
        minimum_longitude=float(lon_edges[0]), maximum_longitude=float(lon_edges[-1]), **window,
    ).load()
    if not all(ds.sizes.values()):
        raise ValueError("the request returned no data")
    for name in ds.variables:
        ds[name].encoding = {}
    ds.to_netcdf(path, engine="netcdf4", encoding={n: {"zlib": True, "complevel": 4} for n in ds.data_vars})


def swath_jobs(only: list[str] | None = None) -> list[Job]:
    """Satellite pass composites (ASCAT), one file per month and pass, plus the static fields."""
    config = load_config()
    result = []
    for source, product in config["static"].items():
        if only and source not in only:
            continue

        def run_static(path: Path, product=product) -> None:
            _subset(product["dataset"], product["variables"], path)

        result.append(Job(source, DATA / "raw" / source / "static.nc", run_static, 0))
    for source, product in config["swath"].items():
        if only and source not in only:
            continue
        for label, item in product["datasets"].items():
            for first, last in _months(*item["period"]):

                def run(path: Path, item=item, product=product, first=first, last=last) -> None:
                    _subset(item["dataset"], product["variables"], path, start_datetime=f"{first}T00:00:00",
                            end_datetime=f"{last}T23:59:59", service="arco-geo-series")

                target = DATA / "raw" / source / label / f"{first:%Y%m}.nc"
                order = 1 if 2010 <= first.year <= 2021 else 2 if first.year > 2021 else 3
                result.append(Job(source, target, run, order))
    return sorted(result, key=lambda j: j.priority)
