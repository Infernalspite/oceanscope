"""In-situ profiles on the 15 project depths.

Argo, BGC-Argo, the INCOIS Indian floats and the Copernicus in-situ files (CTD, XBT, bottles,
gliders, moorings) become one table layout: one row per profile. Only good-flag values are used,
in-situ temperature is converted to potential temperature (TEOS-10), and a depth is left empty when
the observations around it are too far apart to interpolate honestly.
"""

import functools
import hashlib
import warnings
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import xarray as xr

from oceandata.domain import load_domain
from oceandata.masks import REGIONS, region_of
from oceandata.runner import DATA

PROFILES = DATA / "processed" / "profiles"
SURFACE = DATA / "processed" / "surface"
GOOD = (b"1", b"2")
BOX_LAT, BOX_LON = (0.0, 32.0), (40.0, 110.0)
# a float kept for scoring is never used to correct the field
SCORING_SHARE = 5


@functools.cache  # every profile asks several times, and each load reads the settings file again
def depths() -> tuple[int, ...]:
    return load_domain().depths_m


def max_gap(depth: float) -> float:
    """Widest spacing, in metres, across which a value may be interpolated."""
    if depth <= 50:
        return 20.0
    if depth <= 200:
        return 50.0
    return 100.0 if depth <= 500 else 200.0


def to_levels(depth, value, targets=None) -> np.ndarray:
    """Values at the target depths; NaN where the profile does not support one.

    The shallowest observation stands for the levels above it only if it is within 10 m of the
    surface. Nothing is extrapolated downwards and wide gaps are not bridged.
    """
    targets = depths() if targets is None else targets
    result = np.full(len(targets), np.nan)
    depth, value = np.asarray(depth, "float64"), np.asarray(value, "float64")
    good = np.isfinite(depth) & np.isfinite(value)
    if not good.any():
        return result
    depth, value = depth[good], value[good]
    depth, first = np.unique(depth, return_index=True)
    value = value[first]
    for k, z in enumerate(targets):
        if z <= depth[0]:
            if depth[0] <= 10 or depth[0] - z <= 1:
                result[k] = value[0]
        elif z <= depth[-1]:
            i = int(np.searchsorted(depth, z))
            if depth[i] - depth[i - 1] <= max_gap(z) or depth[i] == z:
                result[k] = np.interp(z, depth[i - 1:i + 1], value[i - 1:i + 1])
        elif z - depth[-1] <= 0.012 * z:  # 1000 dbar is about 992 m
            result[k] = value[-1]
    return result


# widest temperatures expected in the North Indian Ocean at each depth (m)
RANGE_DEPTH = (0, 50, 100, 150, 200, 300, 500, 700, 1000, 2000)
RANGE_LOW = (15.0, 13.0, 11.0, 10.0, 9.5, 8.5, 7.0, 5.5, 4.0, 1.8)
RANGE_HIGH = (36.0, 35.0, 33.0, 31.0, 28.0, 25.0, 21.0, 19.0, 17.0, 12.0)


def plausible(depth: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Which observations are possible here. Some faulty floats pass the delivered quality flags."""
    low = np.interp(depth, RANGE_DEPTH, RANGE_LOW)
    high = np.interp(depth, RANGE_DEPTH, RANGE_HIGH)
    return (temperature >= low) & (temperature <= high)


def plausible_salinity(salinity: np.ndarray) -> np.ndarray:
    return (salinity > 2) & (salinity < 43)


def stuck_sensor(depth: np.ndarray, temperature: np.ndarray) -> bool:
    """The same reading over 200 m of water column means the sensor did not respond."""
    upper = depth < 500
    if upper.sum() < 3 or np.ptp(depth[upper]) < 200:
        return False
    return bool(np.ptp(temperature[upper]) < 0.1)


def potential_temperature(temperature, salinity, pressure, lon, lat) -> np.ndarray:
    """Potential temperature at the surface reference. Missing salinity is taken as 35."""
    salinity = np.where(np.isfinite(salinity), salinity, 35.0)
    absolute = gsw.SA_from_SP(salinity, pressure, lon, lat)
    return gsw.pt0_from_t(absolute, temperature, pressure)


def scoring_float(platform: str) -> bool:
    """A fixed, arbitrary fifth of all platforms, chosen by ID alone."""
    return int(hashlib.sha256(str(platform).encode()).hexdigest(), 16) % SCORING_SHARE == 0


def record(source: str, platform: str, cycle: int, time, lat: float, lon: float, mode: str,
           pressure, temperature, salinity, depth=None) -> dict | None:
    """One table row from one profile of in-situ temperature (and salinity) against pressure."""
    if not (BOX_LAT[0] <= lat <= BOX_LAT[1] and BOX_LON[0] <= lon <= BOX_LON[1]):
        return None
    if REGIONS[int(region_of(lat, lon))] == "pacific" or pd.isna(time):
        return None
    pressure = np.asarray(pressure, "float64")
    temperature = np.asarray(temperature, "float64")
    salinity = np.asarray(salinity, "float64")
    if depth is None:
        depth = -gsw.z_from_p(pressure, lat)
    valid = np.isfinite(depth) & np.isfinite(temperature)
    if not valid.any() or stuck_sensor(depth[valid], temperature[valid]):
        return None
    valid &= plausible(np.where(valid, depth, 0.0), np.where(valid, temperature, 0.0))
    if not valid.any():
        return None
    salinity = np.where(plausible_salinity(salinity), salinity, np.nan)
    theta = potential_temperature(temperature[valid], salinity[valid], pressure[valid], lon, lat)
    t = to_levels(depth[valid], theta)
    if not np.isfinite(t).any():
        return None
    s = to_levels(depth[valid], salinity[valid])
    levels = depths()
    row = {"source": source, "platform": str(platform), "cycle": int(cycle), "time": pd.Timestamp(time),
           "lat": float(lat), "lon": float(lon), "mode": mode,
           "region": REGIONS[int(region_of(lat, lon))], "scoring": scoring_float(platform),
           "max_depth": float(np.max(depth[valid])), "has_salinity": bool(np.isfinite(s).any())}
    row.update({f"t{z}": float(v) for z, v in zip(levels, t)})
    row.update({f"s{z}": float(v) for z, v in zip(levels, s)})
    return row


# ---------------------------------------------------------------- Argo
def _text(values) -> str:
    """A character array as text. Padding characters arrive as missing values and are dropped."""
    parts = [v for v in np.atleast_1d(values).tolist() if isinstance(v, bytes)]
    return b"".join(parts).decode("ascii", "ignore").strip()


def _good(values: np.ndarray, flags: np.ndarray, allowed=GOOD) -> np.ndarray:
    return np.where(np.isin(flags, allowed), values, np.nan)


def argo_file(path: Path, source: str = "argo") -> list[dict]:
    """Every good profile of one float file (`*_prof.nc`)."""
    rows, seen = [], set()
    with xr.open_dataset(path, concat_characters=False) as ds:
        ds = ds.load()
    for i in range(ds.sizes["N_PROF"]):
        if not np.isin(ds["POSITION_QC"].values[i], (b"1", b"2", b"5", b"8")):
            continue
        if not np.isin(ds["JULD_QC"].values[i], (b"1", b"2", b"5", b"8")):
            continue
        platform = _text(ds["PLATFORM_NUMBER"].values[i])
        cycle = ds["CYCLE_NUMBER"].values[i]
        cycle = -1 if not np.isfinite(cycle) else int(cycle)
        direction = _text(ds["DIRECTION"].values[i]) if "DIRECTION" in ds else "A"
        if (cycle, direction) in seen:  # later entries are secondary samplings of the same dive
            continue
        mode = _text(ds["DATA_MODE"].values[i])
        suffix = "" if mode == "R" else "_ADJUSTED"
        values = {}
        for name in ("PRES", "TEMP", "PSAL"):
            key = name + suffix
            if key not in ds:
                values[name] = np.full(ds.sizes["N_LEVELS"], np.nan)
                continue
            values[name] = _good(ds[key].values[i], ds[f"{key}_QC"].values[i])
        row = record(source, platform, cycle, ds["JULD"].values[i], ds["LATITUDE"].values[i],
                     ds["LONGITUDE"].values[i], mode, values["PRES"], values["TEMP"], values["PSAL"])
        if row:
            seen.add((cycle, direction))
            rows.append(row)
    return rows


BGC_NAMES = {"CHLA": "chl", "DOXY": "o2", "NITRATE": "no3"}


def bgc_file(path: Path) -> list[dict]:
    """Chlorophyll, oxygen and nitrate from a synthetic BGC profile file, adjusted values only."""
    rows = []
    with xr.open_dataset(path, concat_characters=False) as ds:
        ds = ds.load()
    for i in range(ds.sizes["N_PROF"]):
        lat, lon = ds["LATITUDE"].values[i], ds["LONGITUDE"].values[i]
        if not (BOX_LAT[0] <= lat <= BOX_LAT[1] and BOX_LON[0] <= lon <= BOX_LON[1]):
            continue
        if not np.isin(ds["POSITION_QC"].values[i], (b"1", b"2", b"5", b"8")):
            continue
        pressure = _good(ds["PRES"].values[i], ds["PRES_QC"].values[i], (b"1", b"2", b"5", b"8"))
        depth = -gsw.z_from_p(pressure.astype("float64"), lat)
        row = {"platform": _text(ds["PLATFORM_NUMBER"].values[i]),
               "cycle": int(np.nan_to_num(ds["CYCLE_NUMBER"].values[i], nan=-1)),
               "time": pd.Timestamp(ds["JULD"].values[i]), "lat": float(lat), "lon": float(lon)}
        found = False
        for name, short in BGC_NAMES.items():
            key = f"{name}_ADJUSTED"
            if key not in ds:
                levels = np.full(len(depths()), np.nan)
            else:
                good = _good(ds[key].values[i], ds[f"{key}_QC"].values[i], (b"1", b"2", b"5", b"8"))
                levels = to_levels(depth, good)
            found |= bool(np.isfinite(levels).any())
            row.update({f"{short}{z}": float(v) for z, v in zip(depths(), levels)})
        if found and not pd.isna(row["time"]):
            rows.append(row)
    return rows


# ---------------------------------------------------------------- Copernicus in-situ files
BLOCK = 20_000  # most time steps read at once: the largest file has two million, far beyond memory


def _records(variable: xr.DataArray, steps: np.ndarray | None) -> np.ndarray:
    """The values of one variable at these time steps (all of them if not said)."""
    if steps is None:
        return variable.values
    if "TIME" not in variable.dims:  # a depth listed once serves every record
        return np.broadcast_to(variable.values, (len(steps), *variable.shape))
    span = variable.isel(TIME=slice(steps[0], steps[-1] + 1)).transpose("TIME", ...)
    return span.values[steps - steps[0]]


def _insitu_values(ds: xr.Dataset, name: str, shape: tuple, steps: np.ndarray | None = None) -> np.ndarray:
    if name not in ds:
        return np.full(shape, np.nan)
    values = _records(ds[name], steps).astype("float64")
    flag = f"{name}_QC"
    if flag in ds:
        values = np.where(np.isin(_records(ds[flag], steps), (1, 2)), values, np.nan)
    return values


def _runs(ds: xr.Dataset, steps: np.ndarray) -> list[np.ndarray]:
    """`steps` cut into pieces that can be read one at a time, without unpacking a chunk twice."""
    chunk = (ds["TEMP"].encoding.get("chunksizes") or (1,))[0]
    size = chunk * (BLOCK // chunk) if chunk <= BLOCK else BLOCK
    return np.split(steps, np.flatnonzero(np.diff(steps // size)) + 1)


def _position(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    count = ds.sizes["TIME"]
    lat = np.broadcast_to(ds["LATITUDE"].values.astype("float64"), (count,))
    lon = np.broadcast_to(ds["LONGITUDE"].values.astype("float64"), (count,))
    if "POSITION_QC" in ds:
        good = np.isin(np.broadcast_to(ds["POSITION_QC"].values, (count,)), (1, 2, 5, 8))
        lat, lon = np.where(good, lat, np.nan), np.where(good, lon, np.nan)
    return lat, lon


def insitu_file(path: Path, platform_type: str) -> list[dict]:
    """Profiles of one in-situ file. Mooring records are averaged to one profile per day."""
    with xr.open_dataset(path) as ds:
        if "TEMP" not in ds or "TIME" not in ds.dims or "DEPTH" not in ds.dims:
            return []
        lat, lon = _position(ds)
        inside = np.flatnonzero((lat >= BOX_LAT[0]) & (lat <= BOX_LAT[1])
                                & (lon >= BOX_LON[0]) & (lon <= BOX_LON[1]))
        if not len(inside):
            return []
        platform = ds.attrs.get("platform_code") or path.stem
        times = ds["TIME"].values
        rows, done = [], 0
        # a day of a mooring is averaged together, so those files, all small, are read in one piece
        for steps in [inside] if platform_type == "MO" else _runs(ds, inside):
            shape = (len(steps), ds.sizes["DEPTH"])
            values = {name: _insitu_values(ds, name, shape, steps)
                      for name in ("PRES", "DEPH", "TEMP", "PSAL")}
            rows += _insitu_rows(platform_type, platform, done, times[steps], lat[steps], lon[steps], values)
            done += len(steps)
    return rows


def _insitu_rows(platform_type: str, platform: str, first_number: int, times: np.ndarray,
                 lat: np.ndarray, lon: np.ndarray, values: dict[str, np.ndarray]) -> list[dict]:
    """Table rows from (record, depth) arrays. `first_number` counts the records read before these."""
    groups: list = [[i] for i in range(len(times))]
    if platform_type == "MO":
        day = times.astype("datetime64[D]")
        groups = [np.flatnonzero(day == d) for d in np.unique(day)]
        times = day.astype("datetime64[ns]")
    rows = []
    for number, members in enumerate(groups, first_number):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a sensor with no good value all day stays missing
            mean = {name: np.nanmean(v[members], axis=0) for name, v in values.items()}
        first = members[0]
        pressure, depth = mean["PRES"], mean["DEPH"]
        if np.isfinite(depth).any():
            pressure = np.where(np.isfinite(pressure), pressure, gsw.p_from_z(-depth, lat[first]))
            depth = np.where(np.isfinite(depth), depth, -gsw.z_from_p(pressure, lat[first]))
        else:
            depth = None
        row = record(platform_type.lower(), platform, number, times[first], lat[first], lon[first],
                     "insitu", pressure, mean["TEMP"], mean["PSAL"], depth)
        if row:
            rows.append(row)
    return rows


def surface_file(path: Path, platform_type: str) -> pd.DataFrame | None:
    """Near-surface temperature and salinity (drifters, ship intakes): daily means per cell."""
    with xr.open_dataset(path) as ds:
        if "TEMP" not in ds or "TIME" not in ds.dims:
            return None
        lat, lon = _position(ds)
        inside = (lat >= 5) & (lat <= 30) & (lon >= 45) & (lon <= 105)
        if not inside.any():
            return None
        ds = ds.isel(TIME=np.flatnonzero(inside)).load()
    lat, lon = _position(ds)
    table = {"time": ds["TIME"].values.astype("datetime64[D]"), "lat": lat, "lon": lon}
    for name, column in (("TEMP", "sst"), ("PSAL", "sss")):
        values = _insitu_values(ds, name, (ds.sizes["TIME"], 1))
        if values.ndim == 2:  # shallowest good value of each time step
            order = np.argmax(np.isfinite(values), axis=1)
            values = values[np.arange(len(values)), order]
        table[column] = values
    table = pd.DataFrame(table).dropna(subset=["lat", "lon"])
    # the delivered flags let faulty sensors through here too: the same limits as for profiles
    table["sst"] = table.sst.where(plausible(0.0, table.sst))
    table["sss"] = table.sss.where(plausible_salinity(table.sss))
    table = table.dropna(subset=["sst", "sss"], how="all")
    if table.empty:
        return None
    table["i"] = np.floor((table.lat - 5) / 0.25).astype(int)
    table["j"] = np.floor((table.lon - 45) / 0.25).astype(int)
    daily = table.groupby(["time", "i", "j"], as_index=False)[["lat", "lon", "sst", "sss"]].mean()
    daily["source"] = platform_type.lower()
    daily["platform"] = path.stem
    return daily


# ---------------------------------------------------------------- INCOIS Indian floats
def incois_csv(path: Path) -> list[dict]:
    table = pd.read_csv(path, skiprows=[1], low_memory=False)
    rows = []
    for (platform, cycle), group in table.groupby(["PLATFORM_NUMBER", "CYCLE_NUMBER"], sort=False):
        adjusted = group["PRES_ADJUSTED"].notna().any() and group["TEMP_ADJUSTED"].notna().any()
        suffix = "_ADJUSTED" if adjusted else ""
        values = {}
        for name in ("PRES", "TEMP", "PSAL"):
            column = name + suffix if name + suffix in group else name
            if column not in group:
                values[name] = np.full(len(group), np.nan)
                continue
            data = pd.to_numeric(group[column], errors="coerce").to_numpy("float64")
            flag = f"{column}_QC"
            if flag in group:
                codes = group[flag].astype(str).str.strip().str.replace(".0", "", regex=False)
                data = np.where(codes.isin(["1", "2"]), data, np.nan)
            values[name] = data
        first = group.iloc[0]
        time = pd.Timestamp(first["time"]).tz_localize(None)
        row = record("incois_floats", str(platform).split(".")[0], cycle, time, float(first["latitude"]),
                     float(first["longitude"]), "A" if adjusted else "R",
                     values["PRES"], values["TEMP"], values["PSAL"])
        if row:
            rows.append(row)
    return rows


# ---------------------------------------------------------------- tables
def _collect(name: str, files: list[Path], reader, folder: Path = PROFILES) -> int:
    rows, frames, broken = [], [], 0
    for path in files:
        try:
            result = reader(path)
        except (OSError, KeyError, ValueError, TypeError, IndexError):
            broken += 1
            continue
        if result is None:
            continue
        frames.append(result) if isinstance(result, pd.DataFrame) else rows.extend(result)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(rows)
    if broken:
        print(f"  {name}: {broken} of {len(files)} files could not be read", flush=True)
    if len(table):
        folder.mkdir(parents=True, exist_ok=True)
        if {"platform", "cycle"} <= set(table.columns):
            table = table.drop_duplicates(subset=["platform", "cycle", "time"], keep="first")
        table = table.sort_values("time").reset_index(drop=True)
        table.to_parquet(folder / f"{name}.parquet", index=False)
    return len(table)


def build_tables() -> dict[str, int]:
    """Rebuild every profile and surface table from the downloaded files."""
    raw = DATA / "raw"
    counts = {
        # the whole-float files first: their delayed-mode values win over the single recent profiles
        "argo": _collect("argo", sorted(raw.glob("argo/*_prof.nc")) + sorted(raw.glob("argo_recent/*.nc")),
                         argo_file),
        "bgc": _collect("bgc", sorted(raw.glob("argo_bgc/*_Sprof.nc")), bgc_file),
        "incois_floats": _collect("incois_floats", sorted(raw.glob("incois/indian_floats/*.csv")), incois_csv),
    }
    for platform in ("CT", "XB", "BO", "GL", "MO", "SM", "ML", "XX", "TX"):
        files = sorted(raw.glob(f"insitu/{platform}/*_{platform}_*.nc"))
        if files:
            counts[platform.lower()] = _collect(platform.lower(), files,
                                                lambda p, t=platform: insitu_file(p, t))
    for platform in ("DB", "TS"):
        files = sorted(raw.glob(f"insitu/{platform}/*.nc"))
        if files:
            counts[f"surface_{platform.lower()}"] = _collect(
                f"surface_{platform.lower()}", files, lambda p, t=platform: surface_file(p, t), SURFACE)
    return counts


def load_profiles(sources=("argo",), start=None, end=None, folder: Path = PROFILES) -> pd.DataFrame:
    """Rows of the chosen tables. A dive listed by both Argo and INCOIS is taken from Argo."""
    frames = [pd.read_parquet(folder / f"{name}.parquet") for name in sources
              if (folder / f"{name}.parquet").exists()]
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    table = table.drop_duplicates(subset=["platform", "cycle", "time"], keep="first")
    if {"argo", "incois_floats"} <= set(sources):
        dive = table.platform + "_" + table.cycle.astype(str)
        table = table[~((table.source == "incois_floats") & dive.isin(dive[table.source == "argo"]))]
    if start is not None:
        table = table[table.time >= pd.Timestamp(start)]
    if end is not None:
        table = table[table.time < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return table.reset_index(drop=True)


def temperatures(table: pd.DataFrame) -> np.ndarray:
    """(profile, depth) array of potential temperature from a profile table."""
    return table[[f"t{z}" for z in depths()]].to_numpy("float64")


def salinities(table: pd.DataFrame) -> np.ndarray:
    return table[[f"s{z}" for z in depths()]].to_numpy("float64")
