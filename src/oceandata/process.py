"""Turn raw downloads into one daily 0.25 degree Zarr store per source and year.

A store holds only the days that have data. Readers put them on a full calendar, so a gap stays a
gap. Stores are rebuilt only when the raw files behind them change.
"""

import shutil
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from functools import cache
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr
from zarr.codecs import BloscCodec

from oceandata import recent, regrid
from oceandata.domain import load_domain
from oceandata.masks import inside_north_indian
from oceandata.runner import DATA

PROCESSED = DATA / "processed"
AIR_DENSITY = 1.225
DRAG = 1.3e-3
EARTH_RADIUS = 6.371e6

# stored as 16-bit integers: (scale, offset)
PACKING = {
    "thetao": (0.001, 20.0), "to": (0.001, 20.0), "so": (0.001, 30.0), "sss": (0.001, 30.0),
    "sss_uncertainty": (0.001, 0.0), "uo": (0.0002, 0.0), "vo": (0.0002, 0.0), "u": (0.0002, 0.0),
    "v": (0.0002, 0.0), "ug": (0.0002, 0.0), "vg": (0.0002, 0.0), "zos": (0.0002, 0.0),
    "mlotst": (0.2, 3000.0), "o2": (0.02, 300.0), "no3": (0.002, 60.0), "sst": (0.001, 20.0),
    "sst_std": (0.0005, 0.0), "sst_front": (0.0002, 0.0), "sst_error": (0.001, 0.0),
    "sla": (0.0001, 0.0), "adt": (0.0001, 0.0), "ugos": (0.0002, 0.0), "vgos": (0.0002, 0.0),
    "u10": (0.002, 0.0), "v10": (0.002, 0.0), "wspd": (0.002, 60.0), "curl": (1e-9, 0.0),
    "logchl": (0.0005, 0.0),
}

# 3D fields and other model fields, downloaded as area-weighted tiles
GRID_SOURCES = ("glorys_thetao", "glorys_so", "glorys_uo", "glorys_vo", "glorys_surface",
                "armor3d_to", "armor3d_so", "bgc_chl", "bgc_o2", "bgc_no3")
# Copernicus satellite fields kept at their own resolution
TILED_SATELLITE = ("ostia", "ostia_nrt", "duacs", "duacs_nrt", "sss_multiobs", "wind_l4", "wind_nrt",
                   "ocean_colour")
# one file per day (or month)
DAILY_FILES = ("mur", "oscar", "oscar_interim", "oscar_nrt", "ccmp", "smap", "smos", "modis_chl")
SOURCES = GRID_SOURCES + TILED_SATELLITE + DAILY_FILES + ("ascat",)


def store_path(source: str, year: int) -> Path:
    return PROCESSED / source / f"{year}.zarr"


def _day_values(times) -> np.ndarray:
    return np.asarray(times).astype("datetime64[D]").astype("datetime64[ns]")


def load_nc(path: Path, names=None) -> dict[str, np.ndarray]:
    """Arrays of a netCDF file, scaled, with missing values as NaN.

    Used instead of xarray where hundreds of files are read: opening one takes a tenth of the time.
    "time" comes back as days (datetime64[ns] at midnight).
    """
    result = {}
    with netCDF4.Dataset(path) as handle:
        for name in names or list(handle.variables):
            if name not in handle.variables:
                continue
            variable = handle.variables[name]
            values = variable[...]
            if name == "time":
                dates = netCDF4.num2date(np.ma.getdata(values), variable.units,
                                         getattr(variable, "calendar", "standard"),
                                         only_use_cftime_datetimes=False, only_use_python_datetimes=True)
                result[name] = _day_values(np.array(np.atleast_1d(dates), dtype="datetime64[s]"))
                continue
            values = np.ma.asarray(values)
            if values.dtype.kind in "fiu" and np.ma.is_masked(values):
                values = values.astype("float64" if values.dtype.itemsize > 4 else "float32").filled(np.nan)
            result[name] = np.ma.getdata(values)
    return result


def _year_of(times: np.ndarray, year: int) -> np.ndarray:
    return times.astype("datetime64[Y]") == np.datetime64(str(year), "Y")


def _coords(times: np.ndarray, depth: bool = False) -> dict:
    domain = load_domain()
    coords = {"time": times, "lat": domain.lat, "lon": domain.lon}
    if depth:
        coords["depth"] = np.asarray(domain.depths_m, dtype="float32")
    return coords


def wind_stress_curl(u: np.ndarray, v: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Vertical wind-stress curl (N/m3) on the project grid from 10 m winds (..., lat, lon)."""
    taux = AIR_DENSITY * DRAG * speed * u
    tauy = AIR_DENSITY * DRAG * speed * v
    return curl_of_stress(taux, tauy)


def curl_of_stress(taux: np.ndarray, tauy: np.ndarray) -> np.ndarray:
    domain = load_domain()
    phi = np.radians(domain.lat)
    dlambda = np.radians(domain.lon[1] - domain.lon[0])
    dphi = np.radians(domain.lat[1] - domain.lat[0])
    east = np.gradient(tauy, dlambda, axis=-1)
    north = np.gradient(taux * np.cos(phi)[:, None], dphi, axis=-2)
    return ((east - north) / (EARTH_RADIUS * np.cos(phi)[:, None])).astype("float32")


# ---------------------------------------------------------------- model fields (tiles of means)
def combine_tiles(paths: list[Path], year: int, names: list[str]) -> xr.Dataset | None:
    """Join the area-weighted tiles of one storage block, for the days of one year."""
    domain = load_domain()
    lat_edges, lon_edges = regrid.target_edges()
    total: dict[str, np.ndarray] = {}
    area_sum = None
    times = None
    has_depth = False
    for path in paths:
        tile = load_nc(path, ["time", "lat", "lon", "area", *names])
        chosen = _year_of(tile["time"], year)
        if not chosen.any():
            return None
        rows = np.searchsorted(domain.lat, tile["lat"] - 1e-6)
        columns = np.searchsorted(domain.lon, tile["lon"] - 1e-6)
        index = np.ix_(rows, columns)
        if times is None:
            times = tile["time"][chosen]
            has_depth = tile["area"].ndim == 3
            lead = (len(times),) + ((len(domain.depths_m),) if has_depth else ())
            for name in names:
                total[name] = np.zeros(lead + (domain.lat.size, domain.lon.size), "float32")
            area_sum = np.zeros(lead[1:] + (domain.lat.size, domain.lon.size), "float64")
        area = np.nan_to_num(np.asarray(tile["area"], "float64"))
        for name in names:
            total[name][(..., *index)] += np.nan_to_num(tile[name][chosen]) * area.astype("float32")
        area_sum[(..., *index)] += area
    full = regrid.cell_area(lat_edges, lon_edges)
    result = xr.Dataset(coords=_coords(times, has_depth))
    dims = ("time", "depth", "lat", "lon") if has_depth else ("time", "lat", "lon")
    for name in names:
        areas = np.broadcast_to(area_sum, total[name].shape)
        result[name] = (dims, regrid.combine(total[name], areas, full).astype("float32"))
    return result


@cache
def _copernicus_blocks(source: str) -> dict:
    """{block folder: [tile paths it must contain]} for one Copernicus product."""
    from oceandata import copernicus

    blocks = defaultdict(list)
    for job in copernicus.jobs([source]):
        blocks[job.target.parent].append(job.target)
    return dict(blocks)


def _block_days(folder: Path) -> tuple[date, date]:
    first, last = folder.name.split("_")
    return (date(int(first[:4]), int(first[4:6]), int(first[6:])),
            date(int(last[:4]), int(last[4:6]), int(last[6:])))


def complete_blocks(source: str, year: int) -> list[list[Path]]:
    """Blocks that overlap the year and have every tile. A part-downloaded block is left out."""
    result = []
    for folder, paths in sorted(_copernicus_blocks(source).items()):
        first, last = _block_days(folder)
        if first.year <= year <= last.year and all(p.exists() for p in paths):
            result.append(sorted(paths))
    return result


def _grid_year(source: str, year: int, blocks: list[list[Path]]) -> xr.Dataset | None:
    with netCDF4.Dataset(blocks[0][0]) as sample:
        names = [n for n in sample.variables if n not in ("area", "time", "lat", "lon", "depth")]
    parts = [p for p in (combine_tiles(paths, year, names) for paths in blocks) if p is not None]
    return xr.concat(parts, dim="time") if parts else None


# ---------------------------------------------------------------- satellite fields
def to_target(source: str, fine: xr.Dataset) -> xr.Dataset:
    """Regrid one piece of a satellite field (time, latitude, longitude) to the project grid."""
    lat, lon = fine["latitude"].values, fine["longitude"].values
    times = _day_values(fine.time.values)
    result = xr.Dataset(coords=_coords(times))
    dims = ("time", "lat", "lon")
    base = source.removesuffix("_nrt")
    if base == "ostia":
        kelvin = fine["analysed_sst"].values.astype("float32") - 273.15
        stats = [regrid.cell_statistics(day, lat, lon) for day in kelvin]
        keep = [s["water"] >= regrid.MIN_SEA_FRACTION - 1e-6 for s in stats]
        for name, key in (("sst", "mean"), ("sst_std", "std"), ("sst_front", "front")):
            result[name] = (dims, np.stack([np.where(k, s[key], np.nan) for s, k in zip(stats, keep)]))
        if "analysis_error" in fine:
            result["sst_error"] = (dims, regrid.area_mean(fine["analysis_error"].values, lat, lon))
    elif base == "duacs":
        for name in fine.data_vars:
            result[name] = (dims, regrid.area_mean(fine[name].values, lat, lon))
    elif source == "sss_multiobs":
        result["sss"] = (dims, regrid.area_mean(fine["sos"].values, lat, lon))
    elif base in ("wind", "wind_l4"):
        u = regrid.area_mean(fine["eastward_wind"].values, lat, lon, min_fraction=0.25)
        v = regrid.area_mean(fine["northward_wind"].values, lat, lon, min_fraction=0.25)
        result["u10"], result["v10"] = (dims, u), (dims, v)
        if "wind_speed" in fine:
            speed = regrid.area_mean(fine["wind_speed"].values, lat, lon, min_fraction=0.25)
            result["wspd"] = (dims, speed)
            result["curl"] = (dims, wind_stress_curl(u, v, speed))
    elif source == "ocean_colour":
        values = fine["CHL"].values
        with np.errstate(invalid="ignore", divide="ignore"):
            logged = np.where(values > 0, np.log10(values), np.nan)
        result["logchl"] = (dims, regrid.area_mean(logged, lat, lon, min_fraction=0.25))
    else:
        raise ValueError(f"no rule for {source}")
    return result


def _tiled_year(source: str, year: int, blocks: list[list[Path]]) -> xr.Dataset | None:
    parts = []
    for paths in blocks:
        tiles = [xr.open_dataset(p) for p in paths]
        try:
            inside = [t.sel(time=slice(f"{year}-01-01", f"{year}-12-31T23:59")) for t in tiles]
            if inside[0].sizes["time"] == 0:
                continue
            months = np.unique(inside[0].time.values.astype("datetime64[M]"))
            for month in months:
                pieces = [t.sel(time=slice(str(month), str(month))).load() for t in inside]
                fine = xr.combine_by_coords(pieces, combine_attrs="drop", data_vars="all")
                parts.append(to_target(source, fine))
        finally:
            for tile in tiles:
                tile.close()
    return xr.concat(parts, dim="time") if parts else None


def read_daily(source: str, path: Path) -> xr.Dataset:
    """One raw file of a day-by-day source, on the project grid."""
    raw = load_nc(path)
    domain = load_domain()
    dims = ("time", "lat", "lon")
    if source == "mur":
        result = xr.Dataset(coords=_coords(raw["time"]))
        for name in ("sst", "sst_std", "sst_front", "water_fraction"):
            result[name] = (dims, raw[name].astype("float32"))
        if not np.allclose(raw["lat"], domain.lat):
            raise ValueError("unexpected grid")
        return result
    if source == "smos":
        lat, lon, sss = raw["latitude"], raw["longitude"], raw["sss"]
        sss = sss.reshape(len(raw["time"]), lat.size, lon.size)
        result = xr.Dataset(coords=_coords(raw["time"]))
        result["sss"] = (dims, regrid.area_mean(sss, lat, lon, min_fraction=0.25))
        return result
    lat, lon = raw["lat"], raw["lon"]
    result = xr.Dataset(coords=_coords(raw["time"]))
    if source.startswith("oscar"):
        for name in ("u", "v", "ug", "vg"):
            result[name] = (dims, regrid.area_mean(raw[name], lat, lon))
    elif source == "smap":
        result["sss"] = (dims, regrid.area_mean(raw["smap_sss"], lat, lon, min_fraction=0.25))
        uncertainty = regrid.area_mean(raw["smap_sss_uncertainty"], lat, lon, min_fraction=0.25)
        result["sss_uncertainty"] = (dims, uncertainty)
    elif source == "modis_chl":
        values = raw["chlor_a"]
        with np.errstate(invalid="ignore", divide="ignore"):
            logged = np.where(values > 0, np.log10(values), np.nan)
        result["logchl"] = (dims, regrid.area_mean(logged, lat, lon, min_fraction=0.1))
    elif source == "ccmp":
        u, v, speed = (raw[n].astype("float64") for n in ("uwnd", "vwnd", "ws"))
        result = xr.Dataset(coords=_coords(raw["time"][:1]))
        daily = {"u10": u.mean(axis=0), "v10": v.mean(axis=0), "wspd": speed.mean(axis=0)}
        for name, values in daily.items():
            result[name] = (dims, regrid.area_mean(values[None], lat, lon))
        # stress is formed every 6 hours and then averaged, because it is not linear in the wind
        stress = [regrid.area_mean((AIR_DENSITY * DRAG * speed * c).mean(axis=0)[None], lat, lon)
                  for c in (u, v)]
        result["curl"] = (dims, curl_of_stress(*stress))
    else:
        raise ValueError(f"no rule for {source}")
    return result


def daily_files(source: str, year: int) -> list[Path]:
    folder = DATA / "raw" / source
    if source == "smos":  # whole months, and the single recent days that daily operation fetches
        return sorted(folder.glob(f"{year}??.nc")) + recent.files(source, year, DATA)
    return sorted((folder / str(year)).glob("*.nc"))


def _daily_year(source: str, year: int, files: list[Path]) -> xr.Dataset | None:
    parts, broken = [], []
    for path in files:
        try:
            parts.append(read_daily(source, path))
        except (OSError, KeyError, ValueError) as error:
            broken.append(f"{path.name}: {error}")
    if broken:
        print(f"  {source} {year}: {len(broken)} files unreadable, first {broken[0]}")
    return xr.concat(parts, dim="time", data_vars="all").sortby("time") if parts else None


# ---------------------------------------------------------------- stores
# ---------------------------------------------------------------- ASCAT
def ascat_files(year: int) -> list[Path]:
    return sorted((DATA / "raw" / "ascat").glob(f"*/{year}??.nc"))


def _ascat_year(source: str, year: int, files: list[Path]) -> xr.Dataset | None:
    """Daily mean of every pass of both satellites that saw a cell. Gaps between swaths stay."""
    days = np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]")
    domain = load_domain()
    names = ("u10", "v10", "taux", "tauy")
    total = {n: np.zeros((days.size, domain.lat.size, domain.lon.size)) for n in names}
    count = {n: np.zeros((days.size, domain.lat.size, domain.lon.size), "int16") for n in names}
    columns = {"u10": "eastward_wind", "v10": "northward_wind", "taux": "eastward_stress",
               "tauy": "northward_stress"}
    for path in files:
        raw = load_nc(path)
        lat, lon = raw["latitude"], raw["longitude"]
        where = (raw["time"].astype("datetime64[D]") - days[0]).astype(int)
        for name, column in columns.items():
            values = regrid.area_mean(raw[column], lat, lon, min_fraction=0.25)
            good = np.isfinite(values)
            np.add.at(total[name], where, np.nan_to_num(values))
            np.add.at(count[name], where, good.astype("int16"))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {n: np.where(count[n] > 0, total[n] / count[n], np.nan).astype("float32") for n in names}
    seen = (count["u10"] > 0).any(axis=(1, 2))
    if not seen.any():
        return None
    result = xr.Dataset(coords=_coords(_day_values(days[seen])))
    dims = ("time", "lat", "lon")
    for name in ("u10", "v10"):
        result[name] = (dims, mean[name][seen])
    result["curl"] = (dims, curl_of_stress(mean["taux"][seen], mean["tauy"][seen]))
    return result


def inputs_of(source: str, year: int) -> tuple[list, str]:
    """The raw files behind a store, and a fingerprint that changes when they do."""
    if source in DAILY_FILES or source == "ascat":
        found = daily_files(source, year) if source != "ascat" else ascat_files(year)
        flat = found
    else:
        found = complete_blocks(source, year)
        if source in recent.COPERNICUS:  # single recent days, each a block of one tile
            found = found + [[path] for path in recent.files(source, year, DATA)]
        flat = [p for block in found for p in block]
    if not flat:
        return [], ""
    newest = max(p.stat().st_mtime for p in flat)
    return found, f"{len(flat)}:{int(newest)}"


def encoding_for(ds: xr.Dataset) -> dict:
    # byte shuffling before compression roughly halves the size of the packed integers
    compressor = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")
    result = {}
    for name in ds.data_vars:
        chunks = (min(31, ds.sizes["time"]),) + ds[name].shape[1:]
        if name in PACKING:
            scale, offset = PACKING[name]
            result[name] = {"dtype": "int16", "scale_factor": scale, "add_offset": offset,
                            "_FillValue": -32767, "chunks": chunks, "compressors": (compressor,)}
        else:
            result[name] = {"dtype": "float32", "chunks": chunks, "compressors": (compressor,)}
    return result


def write_store(ds: xr.Dataset, path: Path, fingerprint: str) -> None:
    for name in list(ds.variables):
        ds[name].encoding = {}
    ds.attrs = {"inputs": fingerprint}
    partial = path.with_name(path.name + ".part")
    shutil.rmtree(partial, ignore_errors=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(partial, mode="w", encoding=encoding_for(ds), consolidated=False)
    shutil.rmtree(path, ignore_errors=True)
    partial.rename(path)


def stored_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    with xr.open_zarr(path, consolidated=False) as ds:
        return ds.attrs.get("inputs")


def build(source: str, year: int, force: bool = False) -> str:
    """Build one store. Returns "built", "current" or "no data"."""
    found, fingerprint = inputs_of(source, year)
    if not found:
        return "no data"
    path = store_path(source, year)
    if not force and stored_fingerprint(path) == fingerprint:
        return "current"
    builder: Callable = (_daily_year if source in DAILY_FILES else _ascat_year if source == "ascat"
                         else _grid_year if source in GRID_SOURCES else _tiled_year)
    ds = builder(source, year, found)
    if ds is None:
        return "no data"
    ds = ds.sortby("time").drop_duplicates("time")
    # waters outside the North Indian Ocean are not part of the project
    keep = xr.DataArray(inside_north_indian(), coords={"lat": ds.lat, "lon": ds.lon}, dims=("lat", "lon"))
    for name in ds.data_vars:
        ds[name] = ds[name].where(keep).astype("float32")
    write_store(ds, path, fingerprint)
    return "built"


def open_year(source: str, year: int) -> xr.Dataset | None:
    path = store_path(source, year)
    return xr.open_zarr(path, consolidated=False) if path.exists() else None
