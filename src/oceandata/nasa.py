"""Download jobs for NASA data: project area only, one file per day (or per 8-day SMAP mean).

MUR is 0.01 degree, too large to keep, so each day is reduced to statistics of the 0.25 degree cells
(mean, sub-grid spread and front strength). OSCAR, CCMP and SMAP are cut out on NASA's servers at
their own resolution. MODIS chlorophyll has no subsetting service: the small global file is read into
memory and only the project area is stored.
"""

import io
import json
import re
import threading
import time
import warnings
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import xarray as xr

from oceandata import regrid
from oceandata.domain import load_domain
from oceandata.opendap import constraint, fetch, index_range
from oceandata.runner import DATA, Job

# a little wider than the project grid, so that edge cells can be interpolated
MARGIN = 0.5
AREA_LAT = (5.0, 30.0)
AREA_LON = (45.0, 105.0)

SOURCES = {
    # name: (short name, first day, extra search arguments)
    "mur": ("MUR-JPL-L4-GLOB-v4.1", "2002-06-01", {}),
    "oscar": ("OSCAR_L4_OC_FINAL_V2.0", "1993-01-01", {}),
    "oscar_interim": ("OSCAR_L4_OC_INTERIM_V2.0", "2020-01-01", {}),
    "oscar_nrt": ("OSCAR_L4_OC_NRT_V2.0", "2023-01-01", {}),
    "ccmp": ("CCMP_WINDS_10M6HR_L4_V3.1", "1993-01-01", {}),
    "smap": ("SMAP_JPL_L3_SSS_CAP_8DAY-RUNNINGMEAN_V5", "2015-04-01", {}),
    "modis_chl": ("MODISA_L3m_CHL", "2002-07-04", {"granule_name": "*.DAY.*9km*"}),
}

_local = threading.local()


def session():
    """One signed-in session per thread. Uses the owner's stored Earthdata login."""
    if not hasattr(_local, "session"):
        import earthaccess

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            earthaccess.login(strategy="netrc")
            _local.session = earthaccess.get_requests_https_session()
    return _local.session


def catalogue(source: str, max_age_hours: float = 24) -> dict[str, str]:
    """{yyyymmdd: url} of every granule of a source. Cached, because listing 9,000 days is slow."""
    short_name, first, search = SOURCES[source]
    cached = DATA / "catalogue" / f"{source}.json"
    if cached.exists() and time.time() - cached.stat().st_mtime < max_age_hours * 3600:
        return json.loads(cached.read_text(encoding="utf-8"))

    import earthaccess

    session()
    found = earthaccess.search_data(short_name=short_name, temporal=(first, str(date.today())), count=-1, **search)
    result = {}
    for granule in found:
        links = granule["umm"].get("RelatedUrls", [])
        if source == "modis_chl":
            url = next((r["URL"] for r in links if r.get("Type") == "GET DATA"), None)
        else:
            url = next((r["URL"] for r in links if r.get("Subtype") == "OPENDAP DATA"), None)
        day = re.search(r"(?<!\d)((?:19|20)\d{6})", granule["umm"]["GranuleUR"])
        if url and day:
            result[day.group(1)] = url
    if not result:
        raise LookupError(f"no files listed for {short_name}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    return result


def _packed(scale: float, offset: float = 0.0) -> dict:
    return {"zlib": True, "complevel": 4, "dtype": "int16", "scale_factor": scale, "add_offset": offset,
            "_FillValue": -32767}


def _write(ds: xr.Dataset, path: Path, encoding: dict) -> None:
    for name in list(ds.variables):
        ds[name].encoding = {}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def _decode(raw: xr.Dataset, name: str) -> np.ndarray:
    """Physical values of a variable fetched with its stored integers and attributes untouched."""
    values = raw[name].values.astype("float64")
    attrs = raw[name].attrs
    for key in ("_FillValue", "missing_value"):
        if key in attrs:
            values[raw[name].values == np.asarray(attrs[key]).ravel()[0]] = np.nan
    return values * float(np.ravel(attrs.get("scale_factor", 1.0))[0]) + float(np.ravel(attrs.get("add_offset", 0.0))[0])


@cache
def grid_ranges(source: str, url: str, lat_name: str, lon_name: str) -> tuple:
    """Index ranges of the project area. A dataset keeps one grid, so this is asked once."""
    axes = fetch(session(), url, constraint({lat_name: (), lon_name: ()}, {}))
    lat = axes[lat_name].values.astype("float64")
    lon = axes[lon_name].values.astype("float64")
    low, high = AREA_LAT[0] - MARGIN, AREA_LAT[1] + MARGIN
    west, east = AREA_LON[0] - MARGIN, AREA_LON[1] + MARGIN
    if source == "mur":  # exact cell edges: the 0.01 degree pixels are aggregated, not interpolated
        low, high, west, east = AREA_LAT[0] - 1e-3, AREA_LAT[1] + 1e-3, AREA_LON[0] - 1e-3, AREA_LON[1] + 1e-3
    return index_range(lat, low, high), index_range(lon, west, east)


# ---------------------------------------------------------------- MUR
def block_statistics(sst: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> xr.Dataset:
    """Mean, spread and front strength of 0.01 degree SST inside each project cell."""
    stats = regrid.cell_statistics(sst, np.round(lat, 2), np.round(lon, 2), lattice=None)
    domain = load_domain()
    result = xr.Dataset(coords={"lat": domain.lat, "lon": domain.lon})
    for name, key in (("sst", "mean"), ("sst_std", "std"), ("sst_front", "front"), ("water_fraction", "water")):
        result[name] = (("lat", "lon"), stats[key])
    return result


def _mur(url: str, day: str, path: Path) -> None:
    (a, b), (c, d) = grid_ranges("mur", url, "lat", "lon")
    ranges = {"time": (0, 0), "lat": (a, b), "lon": (c, d)}
    dims = ("time", "lat", "lon")
    wanted = {"lat": ("lat",), "lon": ("lon",), "analysed_sst": dims, "mask": dims}
    raw = fetch(session(), url, constraint(wanted, ranges))
    kelvin = _decode(raw, "analysed_sst")[0]
    # mask value 1 is open water; lakes, land and ice are left out
    kelvin[raw["mask"].values[0] != 1] = np.nan
    if not np.isfinite(kelvin).any():
        raise ValueError("no sea values in the response")
    stats = block_statistics(kelvin - 273.15, raw["lat"].values.astype("float64"), raw["lon"].values.astype("float64"))
    stats = stats.expand_dims(time=[np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}", "ns")])
    _write(stats, path, {"sst": _packed(0.001, 20), "sst_std": _packed(0.0005), "sst_front": _packed(0.0002),
                         "water_fraction": _packed(0.0001)})


# ---------------------------------------------------------------- OSCAR, CCMP, SMAP, MODIS
def _day64(day: str) -> np.datetime64:
    return np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}", "ns")


def _oscar(source: str, url: str, day: str, path: Path) -> None:
    (a, b), (c, d) = grid_ranges(source, url, "lat", "lon")
    ranges = {"time": (0, 0), "latitude": (a, b), "longitude": (c, d)}
    dims = ("time", "longitude", "latitude")
    names = ("u", "v", "ug", "vg")
    wanted = {"lat": ("latitude",), "lon": ("longitude",), **{n: dims for n in names}}
    raw = fetch(session(), url, constraint(wanted, ranges))
    ds = xr.Dataset(coords={"time": [_day64(day)], "lat": raw["lat"].values, "lon": raw["lon"].values})
    for name in names:
        ds[name] = (("time", "lat", "lon"), _decode(raw, name).transpose(0, 2, 1).astype("float32"))
    if not np.isfinite(ds["u"]).any():
        raise ValueError("no sea values in the response")
    _write(ds, path, {name: _packed(0.0005) for name in names})


def _ccmp(url: str, day: str, path: Path) -> None:
    (a, b), (c, d) = grid_ranges("ccmp", url, "latitude", "longitude")
    steps = 4
    ranges = {"time": (0, steps - 1), "latitude": (a, b), "longitude": (c, d)}
    dims = ("time", "latitude", "longitude")
    names = ("uwnd", "vwnd", "ws", "nobs")
    wanted = {"latitude": ("latitude",), "longitude": ("longitude",), "time": ("time",), **{n: dims for n in names}}
    raw = fetch(session(), url, constraint(wanted, ranges))
    hours = np.arange(steps) * np.timedelta64(6, "h")
    ds = xr.Dataset(coords={"time": _day64(day) + hours, "lat": raw["latitude"].values, "lon": raw["longitude"].values})
    for name in names:
        ds[name] = (("time", "lat", "lon"), _decode(raw, name).astype("float32"))
    _write(ds, path, {"uwnd": _packed(0.002), "vwnd": _packed(0.002), "ws": _packed(0.002),
                      "nobs": {"zlib": True, "dtype": "int16", "_FillValue": -32767}})


def _smap(url: str, day: str, path: Path) -> None:
    (a, b), (c, d) = grid_ranges("smap", url, "latitude", "longitude")
    ranges = {"latitude": (a, b), "longitude": (c, d)}
    dims = ("latitude", "longitude")
    names = ("smap_sss", "smap_sss_uncertainty", "land_fraction")
    wanted = {"latitude": ("latitude",), "longitude": ("longitude",), **{n: dims for n in names}}
    raw = fetch(session(), url, constraint(wanted, ranges))
    ds = xr.Dataset(coords={"time": [_day64(day)], "lat": raw["latitude"].values, "lon": raw["longitude"].values})
    for name in names:
        values = _decode(raw, name)
        ds[name] = (("time", "lat", "lon"), values[None].astype("float32"))
    ds.attrs["window"] = "8-day running mean; time is the date in the granule name"
    _write(ds, path, {"smap_sss": _packed(0.001, 30), "smap_sss_uncertainty": _packed(0.001),
                      "land_fraction": _packed(0.0001)})


def _modis(url: str, day: str, path: Path) -> None:
    response = session().get(url, timeout=600)
    response.raise_for_status()
    with xr.open_dataset(io.BytesIO(response.content), engine="h5netcdf") as whole:
        area = whole["chlor_a"].sel(lat=slice(AREA_LAT[1] + MARGIN, AREA_LAT[0] - MARGIN),
                                    lon=slice(AREA_LON[0] - MARGIN, AREA_LON[1] + MARGIN))
        area = area.load().sortby("lat").astype("float32")
    ds = area.to_dataset(name="chlor_a").expand_dims(time=[_day64(day)])
    ds.attrs.clear()
    _write(ds, path, {"chlor_a": {"zlib": True, "complevel": 4, "dtype": "float32"}})


def _runner(source: str, url: str, day: str):
    if source == "mur":
        return lambda path: _mur(url, day, path)
    if source.startswith("oscar"):
        return lambda path: _oscar(source, url, day, path)
    handler = {"ccmp": _ccmp, "smap": _smap, "modis_chl": _modis}[source]
    return lambda path: handler(url, day, path)


def priority(day: str) -> int:
    """Training and validation years first, then calibration and test, then the pretraining years."""
    year = int(day[:4])
    if year < 2010:
        return 3
    return 1 if year <= 2021 else 2


def target(source: str, day: str) -> Path:
    return DATA / "raw" / source / day[:4] / f"{day}.nc"


def jobs_for(sources: list[str]) -> list[Job]:
    listings = {name: catalogue(name) for name in sources}
    result = []
    for source, listing in listings.items():
        # final OSCAR replaces interim, interim replaces near-real-time
        better = {"oscar_interim": ["oscar"], "oscar_nrt": ["oscar", "oscar_interim"]}.get(source, [])
        covered = set().union(*(listings.get(b) or catalogue(b) for b in better)) if better else set()
        for day, url in listing.items():
            if day not in covered:
                result.append(Job(source, target(source, day), _runner(source, url, day), priority(day)))
    return sorted(result, key=lambda j: (j.priority, -int(j.target.stem)))


def subset_jobs(only: list[str] | None = None) -> list[Job]:
    return jobs_for([s for s in SOURCES if s != "mur" and (not only or s in only)])


def mur_jobs(only: list[str] | None = None) -> list[Job]:
    return jobs_for(["mur"]) if not only or "mur" in only else []
