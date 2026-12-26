"""Download jobs for the sources that are not gridded Copernicus or NASA products.

Climate indices, cyclone tracks, bathymetry, SMOS salinity, Argo and BGC-Argo floats, INCOIS products
and the Copernicus in-situ files (CTD, gliders, XBT, bottles, moorings, drifters, ship records).
"""

import os
import re
import shutil
import threading
import time
import warnings
from datetime import date
from functools import cache
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from oceandata.runner import DATA, Job

AREA_LAT = (5.0, 30.0)
AREA_LON = (45.0, 105.0)
# observations just outside the grid still help to correct it, so floats are taken from a wider box
WIDE_LAT = (0.0, 32.0)
WIDE_LON = (40.0, 110.0)

INDICES = {
    "oni": ("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", "oni.ascii.txt"),
    "dmi": ("https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data", "dmi.had.long.data"),
    "ibtracs": (
        ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
         "v04r01/access/csv/ibtracs.NI.list.v04r01.csv"),
        "ibtracs_north_indian.csv",
    ),
}
ETOPO = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s"
SMOS = "https://coastwatch.noaa.gov/erddap/griddap/noaacwSMOSsssDaily"
GDAC = "https://data-argo.ifremer.fr"
INCOIS = "https://erddap.incois.gov.in/erddap"
INCOIS_GRIDS = (
    "incois_argo_10day_McCreary",
    "incois_argo_10d_VAM",
    "incois_argo_mnt_McCreary",
    "incois_argo_mnt_VAM",
    "incois_valueadded_products_datasets",
    "incois_argo_sst_weekly",
    "ascat_daily_datasets",
    "ascat_mnt_datasets",
    "incois_quickscat_daily_datasets",
    "incois_quickscat_mnt_datasets",
    "incois_tmi_3day_datasets",
    "incois_oceansat2_datasets",
    "IRS_chlorophyll_datasets",
    "NOAA_AVHRR_AMSR_datasets",
    "AMSRE_MONTHLY_GLOBAL",
)
INSITU = "cmems_obs-ins_glo_phybgcwav_mynrt_na_irr"
INSITU_BATCH = 100
# time steps to one INCOIS request: a month of a daily grid, minutes rather than hours of a slow server
STEPS_AT_ONCE = 31

_local = threading.local()


def http() -> requests.Session:
    if not hasattr(_local, "session"):
        import truststore

        # INCOIS omits an intermediate certificate; the operating system can complete the chain
        truststore.inject_into_ssl()
        _local.session = requests.Session()
    return _local.session


def save_again(url: str, path: Path, attempts: int = 5) -> None:
    """`save` for files needed to list the jobs, where the runner's own retries do not apply."""
    for attempt in range(1, attempts + 1):
        try:
            return save(url, path)
        except OSError:  # every requests error is an OSError
            if attempt == attempts:
                raise
            time.sleep(10 * attempt)


def save(url: str, path: Path, timeout: int = 900) -> None:
    with http().get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with path.open("wb") as handle:
            for chunk in response.iter_content(1 << 16):
                handle.write(chunk)


def _fetch_job(source: str, url: str, name: str, priority: int) -> Job:
    return Job(source, DATA / "raw" / source / name, lambda path: save(url, path), priority)


def _fresh(path: Path, days: float) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < days * 86400


# ------------------------------------------------------------ small single files
def index_jobs() -> list[Job]:
    return [_fetch_job(name, url, file, 0) for name, (url, file) in INDICES.items()]


def bathymetry_jobs() -> list[Job]:
    # every 4th point of the 15 arc-second grid is one arc-minute, still 15 times finer than the project
    query = f"z[({AREA_LAT[0]}):4:({AREA_LAT[1]})][({AREA_LON[0]}):4:({AREA_LON[1]})]"
    return [_fetch_job("bathymetry", f"{ETOPO}.nc?{quote(query)}", "etopo2022_1arcmin.nc", 0)]


# ------------------------------------------------------------ SMOS
def months(first: date, last: date) -> list[tuple[date, date]]:
    result = []
    for start in pd.date_range(first.replace(day=1), last, freq="MS"):
        end = (start + pd.offsets.MonthEnd(1)).date()
        result.append((max(start.date(), first), min(end, last)))
    return result


@cache
def coverage(server: str, dataset: str) -> dict:
    """Time and position range of an ERDDAP grid, and the names of its dimensions and variables."""
    response = http().get(f"{server}/info/{dataset}/index.csv", timeout=300)
    response.raise_for_status()
    import io

    table = pd.read_csv(io.StringIO(response.text)).fillna("")
    attrs = {(r["Variable Name"], r["Attribute Name"]): str(r["Value"]) for _, r in table.iterrows()}
    dims = list(table[table["Row Type"] == "dimension"]["Variable Name"])
    names = list(table[table["Row Type"] == "variable"]["Variable Name"])
    result = {"dims": dims, "variables": names}
    for key in ("time_coverage_start", "time_coverage_end"):
        result[key] = attrs.get(("NC_GLOBAL", key), "")[:10]
    for dim in dims:
        low_high = attrs.get((dim, "actual_range"), "")
        if low_high:
            result[dim] = tuple(float(v) for v in low_high.split(","))
    return result


def smos_url(first: str, last: str) -> str:
    """One NetCDF of SMOS sea surface salinity over the project area between two times."""
    query = (f"sss[({first}):({last})][(0.0)]"
             f"[({AREA_LAT[0]}):({AREA_LAT[1]})][({AREA_LON[0]}):({AREA_LON[1]})]")
    return f"{SMOS}.nc?{quote(query)}"


def smos_jobs() -> list[Job]:
    last = date.today()
    jobs = []
    for start, end in months(date(2010, 6, 1), last):

        def run(path: Path, start=start, end=end) -> None:
            info = coverage("https://coastwatch.noaa.gov/erddap", "noaacwSMOSsssDaily")
            first = max(str(start), info["time_coverage_start"])
            final = min(str(end), info["time_coverage_end"])
            if first > final:
                raise ValueError("month outside the dataset")
            save(smos_url(f"{first}T00:00:00Z", f"{final}T23:59:59Z"), path)

        # the running month is left for the near-real-time update
        if end < last:
            target = DATA / "raw" / "smos" / f"{start:%Y%m}.nc"
            jobs.append(Job("smos", target, run, 2 if start.year >= 2010 else 3))
    return jobs


# ------------------------------------------------------------ Argo
def _argo_index(name: str, max_age_days: float = 7) -> pd.DataFrame:
    local = DATA / "catalogue" / name
    if not _fresh(local, max_age_days):
        local.parent.mkdir(parents=True, exist_ok=True)
        sample = DATA / "samples" / "argo" / name
        if _fresh(sample, max_age_days):
            shutil.copyfile(sample, local)
        else:
            partial = local.with_name(f"{local.name}.{os.getpid()}.part")
            save_again(f"{GDAC}/{name}", partial)
            partial.replace(local)
    return pd.read_csv(local, comment="#", compression="gzip", dtype={"date": str, "date_update": str})


def floats_in_area(table: pd.DataFrame) -> list[str]:
    """`dac/wmo` of every float with at least one profile inside the wider box."""
    inside = table[table.latitude.between(*WIDE_LAT) & table.longitude.between(*WIDE_LON)]
    parts = inside.file.str.split("/", n=2, expand=True)
    return sorted(set(parts[0] + "/" + parts[1])) if len(inside) else []


def argo_jobs() -> list[Job]:
    """Whole float files. Floats that reported in the evaluation years (2021 on) come first, because
    every score against floats depends on them."""
    jobs = []
    for source, index, suffix in (
        ("argo", "ar_index_global_prof.txt.gz", "prof"),
        ("argo_bgc", "argo_synthetic-profile_index.txt.gz", "Sprof"),
    ):
        table = _argo_index(index)
        current = set(floats_in_area(table[table.date.fillna("").str[:8] >= "20210101"]))
        for entry in floats_in_area(table):
            wmo = entry.split("/")[1]
            name = f"{wmo}_{suffix}.nc"
            jobs.append(_fetch_job(source, f"{GDAC}/dac/{entry}/{name}", name, 1 if entry in current else 2))
    return jobs


# ------------------------------------------------------------ INCOIS
def _clamp(info: dict, dim: str, wanted: tuple) -> str:
    low, high = info.get(dim, wanted)
    return f"[({max(wanted[0], low)}):({min(wanted[1], high)})]"


def incois_grid_query(info: dict, first: str, last: str) -> str:
    """All variables of an ERDDAP grid over the project area, every level."""
    selectors = ""
    for dim in info["dims"]:
        if dim == "time":
            selectors += f"[({first}):({last})]"
        elif dim == "latitude":
            selectors += _clamp(info, dim, AREA_LAT)
        elif dim == "longitude":
            selectors += _clamp(info, dim, AREA_LON)
        else:
            low, high = info.get(dim, (0, 0))
            selectors += f"[({low}):({high})]"
    return ",".join(f"{name}{selectors}" for name in info["variables"])


@cache
def time_steps(server: str, dataset: str) -> list[str]:
    """The times an ERDDAP grid really has. A request reaching past the last one is refused."""
    response = http().get(f"{server}/griddap/{dataset}.csv0?time", timeout=300)
    response.raise_for_status()
    return response.text.split()


def join_parts(parts: list[Path], path: Path) -> None:
    """Consecutive pieces of one grid as a single compressed NetCDF, holding one time step at a time."""
    import netCDF4

    with netCDF4.Dataset(path, "w") as joined:
        offset = 0
        for part in parts:
            with netCDF4.Dataset(part) as piece:
                piece.set_auto_maskandscale(False)  # copy the stored values as they are
                if not offset:
                    joined.setncatts({k: piece.getncattr(k) for k in piece.ncattrs()})
                    for name, dimension in piece.dimensions.items():
                        joined.createDimension(name, None if name == "time" else len(dimension))
                    for name, variable in piece.variables.items():
                        attributes = {k: variable.getncattr(k) for k in variable.ncattrs()}
                        copy = joined.createVariable(name, variable.dtype, variable.dimensions, zlib=True,
                                                     fill_value=attributes.pop("_FillValue", None))
                        copy.set_auto_maskandscale(False)
                        copy.setncatts(attributes)
                        if "time" not in variable.dimensions:
                            copy[:] = variable[:]
                steps = len(piece.dimensions["time"])
                for name, variable in piece.variables.items():
                    if "time" in variable.dimensions:
                        for step in range(steps):
                            joined[name][offset + step] = variable[step]
                offset += steps


def save_grid(info: dict, dataset: str, times: list[str], path: Path) -> None:
    """The project area at these time steps, at most STEPS_AT_ONCE of them to a request.

    A request the server still calls too big is halved. A piece that has arrived waits beside the target
    until the whole is written, so a dropped connection or a stopped run costs only the piece in flight."""
    if len(times) <= STEPS_AT_ONCE:
        query = incois_grid_query(info, times[0], times[-1])
        try:
            save(f"{INCOIS}/griddap/{dataset}.nc?{quote(query)}", path)
            return
        except requests.HTTPError as error:
            if error.response.status_code != 413 or len(times) == 1:
                raise
        pieces = [times[: len(times) // 2], times[len(times) // 2 :]]
    else:
        pieces = [times[start : start + STEPS_AT_ONCE] for start in range(0, len(times), STEPS_AT_ONCE)]
    # named by the times it holds, not by the process, so that a later run finds it too
    parts = [path.with_name(f"{chosen[0]}_{chosen[-1]}.piece".replace(":", "")) for chosen in pieces]
    for part, chosen in zip(parts, pieces, strict=True):
        if not part.exists():  # an earlier try or run may have got this far
            arriving = part.with_name(f"{part.name}.{os.getpid()}.part")
            save_grid(info, dataset, chosen, arriving)
            arriving.replace(part)
    join_parts(parts, path)
    for part in parts:
        part.unlink(missing_ok=True)


def incois_jobs() -> list[Job]:
    jobs = []
    for dataset in INCOIS_GRIDS:
        try:
            info = coverage(INCOIS, dataset)
            if not info["time_coverage_start"] or not {"latitude", "longitude"} <= set(info["dims"]):
                continue
            times = time_steps(INCOIS, dataset)
        except Exception as error:  # noqa: BLE001 - one missing dataset must not stop the rest
            print(f"INCOIS {dataset}: no description ({error})")
            continue
        for year in sorted({t[:4] for t in times}):
            chosen = [t for t in times if t[:4] == year]

            def run(path: Path, dataset=dataset, info=info, chosen=chosen) -> None:
                save_grid(info, dataset, chosen, path)

            target = DATA / "raw" / "incois" / dataset / f"{year}.nc"
            jobs.append(Job("incois", target, run, 1))

    today = date.today()
    for year in range(2002, today.year + 1):
        query = (
            f"&time%3E={year}-01-01&time%3C{year + 1}-01-01"
            f"&latitude%3E={WIDE_LAT[0]}&latitude%3C={WIDE_LAT[1]}"
            f"&longitude%3E={WIDE_LON[0]}&longitude%3C={WIDE_LON[1]}"
        )
        url = f"{INCOIS}/tabledap/Indian_ARGO_Floats.csv?{query}"
        if year <= 2025:  # the INCOIS table ends in April 2025
            jobs.append(Job("incois", DATA / "raw" / "incois" / "indian_floats" / f"{year}.csv",
                            lambda path, url=url: save(url, path), 1))
    return jobs


# ------------------------------------------------------------ Copernicus in-situ
def insitu_index() -> pd.DataFrame:
    """One row per history file whose box overlaps the wider area (positions are checked later)."""
    folder = DATA / "catalogue" / "insitu_index"
    index = folder / "index_history.txt"
    if not _fresh(index, 30):
        import copernicusmarine

        copernicusmarine.get(dataset_id=INSITU, index_parts=True, output_directory=folder,
                             no_directories=True, disable_progress_bar=True, overwrite=True)
    columns = ["catalog", "file", "lat_min", "lat_max", "lon_min", "lon_max", "start", "end",
               "provider", "updated", "mode", "parameters"]
    table = pd.read_csv(index, comment="#", header=None, names=columns, encoding_errors="replace",
                        low_memory=False)
    overlaps = ((table.lat_max >= WIDE_LAT[0]) & (table.lat_min <= WIDE_LAT[1])
                & (table.lon_max >= WIDE_LON[0]) & (table.lon_min <= WIDE_LON[1]))
    table = table[overlaps].copy()
    table["name"] = table.file.str.split("/").str[-1]
    pieces = table["name"].str.split("_", expand=True)
    table["kind"], table["platform"] = pieces[1], pieces[2]
    # profiling floats come from the Argo centre itself; wave spectra are not used
    return table[(table.platform != "PF") & table.kind.isin(["PR", "TS"])]


def insitu_jobs() -> list[Job]:
    jobs = []
    for platform, group in insitu_index().groupby("platform"):
        names = sorted(group["name"].unique())
        folder = DATA / "raw" / "insitu" / platform
        for number, start in enumerate(range(0, len(names), INSITU_BATCH)):
            batch = names[start:start + INSITU_BATCH]

            def run(path: Path, batch=batch, folder=folder) -> None:
                import copernicusmarine

                todo = [n for n in batch if not (folder / n).exists()]
                if todo:
                    copernicusmarine.get(
                        dataset_id=INSITU,
                        dataset_part="history",
                        regex="/(" + "|".join(re.escape(n) for n in todo) + ")$",
                        output_directory=folder,
                        no_directories=True,
                        overwrite=True,
                        disable_progress_bar=True,
                    )
                missing = [n for n in batch if not (folder / n).exists()]
                if missing:
                    raise OSError(f"{len(missing)} files not received, first {missing[0]}")
                path.write_text("\n".join(batch) + "\n", encoding="utf-8")

            target = folder / f"batch_{number:03d}_{len(batch):03d}.done"
            jobs.append(Job("insitu", target, run, 1 if platform in ("CT", "GL", "MO", "BO", "XB") else 3))
    return jobs


GROUPS = {
    "indices": index_jobs,
    "bathymetry": bathymetry_jobs,
    "smos": smos_jobs,
    "argo": argo_jobs,
    "incois": incois_jobs,
    "insitu": insitu_jobs,
}


def salinity_jobs(only: list[str] | None = None) -> list[Job]:
    """SMOS on its own provider: it is a model input and should not wait behind a thousand floats."""
    return smos_jobs()


def grid_jobs(only: list[str] | None = None) -> list[Job]:
    """INCOIS on its own provider: the event and derived-product checks need it."""
    return incois_jobs()


def jobs(only: list[str] | None = None) -> list[Job]:
    result = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, build in GROUPS.items():
            if only and name not in only:
                continue
            try:
                result += build()
            except Exception as error:  # noqa: BLE001 - an unreachable portal must not stop the others
                print(f"{name}: cannot list its files now ({type(error).__name__}: {str(error)[:200]})")
    return sorted(result, key=lambda j: j.priority)
