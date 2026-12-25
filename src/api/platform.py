"""The rest of the platform: trust, anomalies, history, cyclones, next float, downloads, uploads, tours.

The reports are plain functions, so that the web routes and the ocean assistant answer from the same code.
"""

from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from api import uploads
from api.fields import BY_KEY, Fields, cell, great_circle_km
from aquadepth import continuous, correction, data
from oceananomaly import gating, heatwaves
from oceandata import db, profiles
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceandata.runner import ROOT
from oceantime import NOTICE, cyclones, design, download, history

TOURS = ROOT / "configs" / "tours.yaml"
MAX_SERIES_DAYS = 800
MAX_DOWNLOAD_DAYS = 366


def numbers(values) -> list:
    """JSON-safe list: NaN becomes null."""
    array = np.asarray(values, "float64")
    return np.where(np.isfinite(array), np.round(array, 4), None).tolist()


def parse_day(text: str) -> np.datetime64:
    try:
        day = np.datetime64(text, "D")
    except ValueError:
        raise HTTPException(422, f"not a date: {text}") from None
    if np.isnat(day):
        raise HTTPException(422, f"not a date: {text}")
    return day


def position(lat: float, lon: float) -> tuple[int, int]:
    where = cell(lat, lon)
    if where is None or not seafloor_mask()[0][where]:
        raise HTTPException(404, "not a sea cell of the project area")
    return where


def same_origin(request: Request) -> None:
    """Accept a change only from this service's own pages: browsers attach Origin to cross-site posts."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname != request.url.hostname:
        raise HTTPException(403, "accepted from this service's own pages only")


def nearest_float(lat: float, lon: float, day: np.datetime64, window: int = 10) -> dict | None:
    table = profiles.load_profiles(("argo",), start=str(day - window + 1), end=str(day))
    if not len(table):
        return None
    distance = great_circle_km(lat, lon, table.lat.to_numpy(), table.lon.to_numpy())
    k = int(np.argmin(distance))
    row = table.iloc[k]
    return {"platform": str(row.platform), "km": round(float(distance[k]), 1),
            "age_days": int((day - np.datetime64(row.time, "D")).astype(int))}


def skill_by_depth(model, region: str) -> dict | None:
    """RMSE and skill against climatology of the model in one region, on the validation floats."""
    path = correction.RESIDUALS / f"{model.variant}_validation.parquet"
    if not path.exists():
        return None
    table = pd.read_parquet(path)
    table = table[table.region == region]
    if not len(table):
        return None
    rmse, skill, count = [], [], []
    for z in load_domain().depths_m:
        residual, predicted = table[f"r{z}"].to_numpy("float64"), table[f"p{z}"].to_numpy("float64")
        valid = np.isfinite(residual) & np.isfinite(predicted)
        if not valid.any():
            rmse.append(np.nan), skill.append(np.nan), count.append(0)
            continue
        observed = residual[valid] + predicted[valid]  # the observed anomaly
        square = float(np.mean(residual[valid] ** 2))
        rmse.append(np.sqrt(square))
        skill.append(1 - square / float(np.mean(observed**2)) if observed.any() else np.nan)
        count.append(int(valid.sum()))
    return {"region": region, "rmse": numbers(rmse), "skill": numbers(skill), "floats": count}


# ---------------------------------------------------------------- reports
def temperature_of(fields: Fields, source: str):
    """`day -> temperature field` of one source."""
    if ("temperature", source) not in BY_KEY:
        raise HTTPException(404, f"no temperature from {source}")
    return lambda day: fields.get("temperature", source, day)


def trust_report(fields: Fields, lat: float, lon: float, date: str) -> dict:
    """How far the estimate at one position can be relied on."""
    day, (i, j) = parse_day(date), position(lat, lon)
    model = fields.model()
    if model is None:
        raise HTTPException(404, "no trained model yet")
    out = {"date": str(day), "depths": list(load_domain().depths_m), "notice": NOTICE,
           "nearest_float": nearest_float(lat, lon, day), "interval": None, "observed_share": None,
           "skill": skill_by_depth(model, str(profiles.REGIONS[int(profiles.region_of(lat, lon))]))}
    interval = fields.interval(day)
    if interval is not None:
        out["interval"] = {k: numbers(v[:, i, j]) for k, v in interval.items()}
    year = int(str(day)[:4])
    if year in data.cached_years():
        out["observed_share"] = float(gating.observed_share(data.Cubes([year]), day)[i, j])
    return out


def anomaly_report(fields: Fields, date: str, source: str = "aquadepth", detector: str | None = None) -> dict:
    """What is unusual on one day, counted over the sea cells."""
    day = parse_day(date)
    analysis = fields.analysis()
    if analysis is None:
        raise HTTPException(404, "the detectors have not been fitted (scripts/anomaly.py)")
    if detector is not None and detector not in analysis.detectors:
        raise HTTPException(422, f"detector must be one of {', '.join(analysis.detectors)}")
    found = fields.unusual(source, day, detector)
    if found is None:
        raise HTTPException(404, f"nothing to analyse on {day} from {source}")
    sea = int(seafloor_mask()[0].sum())
    status = found["status"]
    levels = load_domain().depths_m
    category = found["heatwave"]
    return {"date": str(day), "source": source, "detector": found["detector"], "sea_cells": sea,
            "status": {name: int((status == code).sum()) for code, name in enumerate(gating.STATUS)},
            "uncertainty_checked": found["uncertainty_checked"], "detectors": list(analysis.detectors),
            "heatwave": {f"{z} m": {name: int((category[levels.index(z)] == code).sum())
                                    for code, name in enumerate(heatwaves.CATEGORIES) if code}
                         for z in (0, 50, 100, 200)},
            "subsurface_warming_cells": int(found["warming"]["flag"].sum()),
            "thermocline_shallower_cells": int((found["thermocline"]["score"] < -2).sum()),
            "thermocline_deeper_cells": int((found["thermocline"]["score"] > 2).sum()),
            "unusual_gradient_cells": int(found["gradients"]["flag"].sum()),
            "new_inversion_cells": int(found["gradients"]["new_inversion"].sum()),
            "record_high_cells": int((found["records"] == 1).any(axis=0).sum()),
            "record_low_cells": int((found["records"] == -1).any(axis=0).sum()), "notice": NOTICE}


def series_report(fields: Fields, region: str, start: str, end: str, name: str = "temperature",
                  source: str = "glorys", depth: int = 0, step: int = 1) -> dict:
    """Regional mean of one quantity through time, next to the climatology."""
    first, last = parse_day(start), parse_day(end)
    days = np.arange(first, last + 1, step)
    if not 0 < days.size <= MAX_SERIES_DAYS:
        raise HTTPException(422, f"between 1 and {MAX_SERIES_DAYS} days at a time")
    if name == "temperature" and depth not in load_domain().depths_m:
        raise HTTPException(422, "no such depth")
    try:
        table = history.series(temperature_of(fields, source), days, region, name, depth)
        normal = history.series(temperature_of(fields, "climatology"), table.day.to_numpy("datetime64[D]"), region,
                                name, depth)
    except (ValueError, KeyError) as error:
        raise HTTPException(422, str(error)) from None
    usual = {str(d)[:10]: v for d, v in zip(normal.day, normal.value)}
    dates = [str(d)[:10] for d in table.day]
    return {"dates": dates, "values": numbers(table.value),
            "normal": numbers([usual.get(d, np.nan) for d in dates]), "notice": NOTICE}


def read_tracks(cache: dict) -> pd.DataFrame:
    """The cyclone tracks, read once."""
    if "tracks" not in cache:
        try:
            cache["tracks"] = db.read_cyclones()
        except FileNotFoundError:
            raise HTTPException(404, "cyclone tracks have not been downloaded") from None
    return cache["tracks"]


def path_of(sid: str, tracks: pd.DataFrame) -> pd.DataFrame:
    try:
        return cyclones.track(sid, tracks)
    except KeyError:
        raise HTTPException(404, f"no storm {sid}") from None


def storm_rows(tracks: pd.DataFrame, first: int = 2010) -> list[dict]:
    found = cyclones.storms(tracks, first=first)
    return [{"sid": r["sid"], "name": r["name"], "start": str(r["start"])[:10], "end": str(r["end"])[:10],
             "max_wind_kt": float(r["max_wind_kt"]) if np.isfinite(r["max_wind_kt"]) else None,
             "class": r["class"]} for r in found.to_dict("records")]


def impact_report(fields: Fields, tracks: pd.DataFrame, sid: str, source: str = "glorys") -> dict:
    found = cyclones.impact(temperature_of(fields, source), path_of(sid, tracks))
    if not found["summary"]["cells"]:
        raise HTTPException(404, f"no {source} fields around the passage of this storm")
    summary = {k: (v if np.isfinite(v) else None) for k, v in found["summary"].items()}
    return {"sid": sid, "source": source, "summary": summary, "notice": NOTICE,
            "maps": {k: numbers(v.ravel()) for k, v in found["maps"].items()}}


def next_float_report(fields: Fields, date: str) -> dict:
    """Where one more float would tell the most."""
    day = parse_day(date)
    spread = None
    interval = fields.interval(day)
    if interval is not None:
        upper = (interval["high"] - interval["low"])[:11] / (2 * 1.645)
        spread = np.where(np.isfinite(upper[0]), np.nanmean(upper, axis=0), np.nan)
    basis = "calibrated uncertainty of the day"
    if spread is None:
        if not (data.CACHE / "stats.npz").exists():
            raise HTTPException(404, "no uncertainty or training statistics yet")
        spread, basis = design.typical_error(), "spread of the anomaly in the training years"
    table = profiles.load_profiles(("argo",), start=str(day - 10), end=str(day))
    found = design.next_float(spread, design.recent_floats(table, day))
    return {"date": str(day), "basis": basis, "best": found["best"], "gain": numbers(found["gain"].ravel()),
            "notice": NOTICE}


# ---------------------------------------------------------------- routes
def router(fields: Fields) -> APIRouter:
    routes = APIRouter()
    cache: dict = {}

    @routes.get("/api/trust")
    def trust(lat: float, lon: float, date: str):
        return trust_report(fields, lat, lon, date)

    @routes.get("/api/anomalies")
    def anomalies(date: str, source: str = "aquadepth", detector: str | None = None):
        return anomaly_report(fields, date, source, detector)

    @routes.get("/api/series")
    def series(region: str, start: str, end: str, name: str = "temperature", source: str = "glorys",
               depth: int = 0, step: int = Query(1, ge=1, le=31)):
        return series_report(fields, region, start, end, name, source, depth, step)

    @routes.get("/api/cyclones")
    def storm_list(first: int = 2010):
        return storm_rows(read_tracks(cache), first)

    @routes.get("/api/cyclones/{sid}")
    def storm(sid: str):
        path = path_of(sid, read_tracks(cache))
        return {"sid": sid, "name": str(path["name"].iloc[0]), "frames": cyclones.replay(path),
                "track": [{"time": str(r.time), "lat": float(r.lat), "lon": float(r.lon),
                           "wind_kt": None if r.wind_kt != r.wind_kt else float(r.wind_kt)}
                          for r in path.itertuples()]}

    @routes.get("/api/cyclones/{sid}/impact")
    def storm_impact(sid: str, source: str = "glorys"):
        return impact_report(fields, read_tracks(cache), sid, source)

    @routes.get("/api/nextfloat")
    def next_float(date: str):
        return next_float_report(fields, date)

    # ------------------------------------------------------------ downloads
    @routes.get("/api/download")
    def download_cut(variable: str, source: str, start: str, end: str | None = None, format: str = "netcdf",
                     depth: int | None = None, south: float = -90, north: float = 90, west: float = -180,
                     east: float = 180):
        if (variable, source) not in BY_KEY:
            raise HTTPException(404, f"no layer {variable}/{source}")
        first, last = parse_day(start), parse_day(end or start)
        if not 0 <= (last - first).astype(int) < MAX_DOWNLOAD_DAYS:
            raise HTTPException(422, f"between 1 and {MAX_DOWNLOAD_DAYS} days at a time")
        if depth is not None and depth not in load_domain().depths_m:
            raise HTTPException(422, "no such depth")
        if format not in ("netcdf", "csv"):
            raise HTTPException(422, "format is netcdf or csv")
        try:
            ds = download.cube(lambda day: fields.get(variable, source, day), np.arange(first, last + 1), variable,
                               source, None if depth is None else [depth], (south, north, west, east))
        except (LookupError, ValueError) as error:
            raise HTTPException(404, str(error)) from None
        if format == "csv" and ds[variable].size > 2_000_000:
            raise HTTPException(413, "too many values for CSV: ask for NetCDF or a smaller box")
        body = download.to_netcdf(ds) if format == "netcdf" else download.to_csv(ds).encode()
        name = f"oceanscope_{variable}_{source}_{first}_{last}.{'nc' if format == 'netcdf' else 'csv'}"
        return Response(body, media_type="application/x-netcdf" if format == "netcdf" else "text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ------------------------------------------------------------ uploads
    @routes.get("/api/uploads")
    def upload_list():
        return uploads.listing()

    @routes.post("/api/uploads")
    async def upload(request: Request, name: str):
        """The request body is the file itself; `name` gives its original name."""
        same_origin(request)
        body = bytearray()
        async for piece in request.stream():
            body += piece
            if len(body) > uploads.MAX_BYTES:
                raise HTTPException(413, "the file is too large")
        try:
            return uploads.save(name, bytes(body))
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    @routes.get("/api/uploads/{upload_id}/field")
    def upload_field(upload_id: str, variable: str, time: int = 0, depth: int = 0):
        try:
            values = uploads.grid_field(upload_id, variable, time, depth)
        except KeyError as error:
            raise HTTPException(404, str(error)) from None
        finite = values[np.isfinite(values)]
        headers = {"X-Shape": ",".join(map(str, values.shape)),
                   "X-Min": f"{finite.min():.4f}" if finite.size else "",
                   "X-Max": f"{finite.max():.4f}" if finite.size else ""}
        return Response(np.ascontiguousarray(values, "<f4").tobytes(), media_type="application/octet-stream",
                        headers=headers)

    @routes.get("/api/uploads/{upload_id}/profiles")
    def upload_profiles(upload_id: str):
        try:
            return uploads.profiles_of(upload_id)
        except KeyError as error:
            raise HTTPException(404, str(error)) from None

    # ------------------------------------------------------------ continuous depth
    def decoder():
        if cache.get("decoder") is None:
            cache["decoder"] = continuous.Continuous.load()
        if cache["decoder"] is None:
            raise HTTPException(404, "the continuous-depth decoder has not been trained")
        return cache["decoder"]

    @routes.get("/api/continuous")
    def any_depth(date: str, lat: float, lon: float, step: int = Query(5, ge=1, le=100)):
        """The column at one position at any spacing, from the surface to the sea floor."""
        day, (i, j) = parse_day(date), position(lat, lon)
        model = decoder()
        levels = load_domain().depths_m
        deepest = max(z for k, z in enumerate(levels) if seafloor_mask()[k, i, j])
        depths = np.arange(0, deepest + 1, step)
        try:
            cubes = model.backbone.cubes([int(str(day)[:4])])
        except RuntimeError as error:
            raise HTTPException(404, str(error)) from None
        if day not in cubes.days(require_target=False):
            raise HTTPException(404, f"no inputs on {day}")
        values = model.temperature(cubes, day, depths, (i, j))[:, i, j]
        return {"date": str(day), "depths": depths.tolist(), "temperature": numbers(values), "notice": NOTICE}

    # ------------------------------------------------------------ outreach
    @routes.get("/api/tours")
    def tours():
        return yaml.safe_load(TOURS.read_text(encoding="utf-8")) if TOURS.exists() else []

    return routes
