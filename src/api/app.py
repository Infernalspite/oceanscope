"""The OceanScope service.

  uvicorn api.app:app --port 8000        (with PYTHONPATH=src, or after `pip install -e .`)

Fields are sent as raw little-endian float32 (depth, lat, lon) with the shape in the headers, which
the viewer reads straight into typed arrays. Everything else is JSON. The service listens on this
machine only unless told otherwise.
"""

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from api import assistant, dap, explanations, observations, ogc, platform
from api.fields import BY_KEY, Fields, cell, great_circle_km
from oceandata.domain import load_domain
from oceandata.masks import DEMONSTRATION, REGIONS, region_grid, seafloor_mask
from oceandata.readers import load_plugins
from oceandata.runner import ROOT

NOTICE = "Research support only. Not an operational forecast or advisory."


def numbers(values) -> list:
    """JSON-safe list: NaN becomes null."""
    array = np.asarray(values, "float64")
    return np.where(np.isfinite(array), np.round(array, 4), None).tolist()


def binary(field: np.ndarray, **headers) -> Response:
    finite = field[np.isfinite(field)]
    meta = {"X-Shape": ",".join(map(str, field.shape)),
            "X-Min": f"{finite.min():.4f}" if finite.size else "",
            "X-Max": f"{finite.max():.4f}" if finite.size else ""}
    meta |= {f"X-{k.title()}": str(v) for k, v in headers.items()}
    return Response(np.ascontiguousarray(field, "<f4").tobytes(), media_type="application/octet-stream",
                    headers=meta)


def parse_day(text: str) -> np.datetime64:
    try:
        return np.datetime64(text, "D")
    except ValueError:
        raise HTTPException(422, f"not a date: {text}") from None


def create_app(fields: Fields | None = None) -> FastAPI:
    fields = fields or Fields()
    insitu = observations.Observations()
    load_plugins()
    app = FastAPI(title="OceanScope", description=NOTICE, version="1.0")
    app.add_middleware(GZipMiddleware, minimum_size=10_000)
    app.state.fields = fields

    def field_or_404(variable: str, source: str, day) -> np.ndarray:
        if (variable, source) not in BY_KEY and (variable, source) not in fields.providers:
            raise HTTPException(404, f"no layer {variable}/{source}")
        field = fields.get(variable, source, day)
        if field is None:
            raise HTTPException(404, f"no {variable} from {source} on {day}")
        return field

    @app.get("/api/meta")
    def meta():
        domain = load_domain()
        return {"lat": domain.lat.tolist(), "lon": domain.lon.tolist(), "depths": list(domain.depths_m),
                "layers": fields.layers(), "regions": list(REGIONS), "demonstration": list(DEMONSTRATION),
                "notice": NOTICE}

    @app.get("/api/days")
    def days(variable: str, source: str):
        if (variable, source) not in BY_KEY:
            raise HTTPException(404, f"no layer {variable}/{source}")
        return [str(d) for d in fields.days(variable, source)]

    @app.get("/api/field")
    def field(variable: str, source: str, date: str, depth: int | None = None, minus: str | None = None):
        day = parse_day(date)
        values = field_or_404(variable, source, day)
        if minus:
            values = values - field_or_404(variable, minus, day)
        if depth is not None and values.ndim == 3:
            levels = load_domain().depths_m
            if depth not in levels:
                raise HTTPException(422, f"depth must be one of {levels}")
            values = values[levels.index(depth)]
        return binary(values, date=str(day))

    @app.get("/api/mask")
    def mask():
        return binary(seafloor_mask().astype("float32"))

    @app.get("/api/regions")
    def regions():
        return binary(region_grid().astype("float32"))

    @app.get("/api/point")
    def point(lat: float, lon: float, date: str, variable: str = "temperature"):
        """The column under one position, from every source that has the day."""
        day = parse_day(date)
        where = cell(lat, lon)
        if where is None:
            raise HTTPException(404, "outside the project area")
        series = {}
        for (name, source), layer in BY_KEY.items():
            if name != variable or not layer.has_depth:
                continue
            values = fields.get(name, source, day)
            if values is not None:
                series[source] = numbers(values[:, where[0], where[1]])
        return {"lat": lat, "lon": lon, "date": str(day), "variable": variable,
                "depths": list(load_domain().depths_m), "series": series}

    @app.get("/api/section")
    def section(lat0: float, lon0: float, lat1: float, lon1: float, date: str,
                variable: str = "temperature", source: str = "glorys", points: int = Query(120, ge=2, le=600)):
        """A vertical slice along a straight line between two positions."""
        values = field_or_404(variable, source, parse_day(date))
        if values.ndim != 3:
            raise HTTPException(422, "this layer has no depth")
        lats, lons = np.linspace(lat0, lat1, points), np.linspace(lon0, lon1, points)
        columns = []
        for lat, lon in zip(lats, lons):
            where = cell(lat, lon)
            columns.append(values[:, where[0], where[1]] if where else np.full(values.shape[0], np.nan))
        step = great_circle_km(lats[:-1], lons[:-1], lats[1:], lons[1:])
        return {"distance_km": numbers(np.concatenate([[0], np.cumsum(step)])), "lat": numbers(lats),
                "lon": numbers(lons), "depths": list(load_domain().depths_m),
                "values": numbers(np.stack(columns, axis=1))}

    @app.get("/api/timeseries")
    def timeseries(lat: float, lon: float, start: str, end: str, variable: str = "temperature",
                   source: str = "glorys", depth: int = 0):
        where = cell(lat, lon)
        if where is None:
            raise HTTPException(404, "outside the project area")
        first, last = parse_day(start), parse_day(end)
        days = np.arange(first, last + 1)
        if days.size > 800:
            raise HTTPException(422, "at most 800 days at a time")
        levels = load_domain().depths_m
        out = []
        for day in days:
            values = fields.get(variable, source, day)
            if values is None:
                out.append(np.nan)
                continue
            if values.ndim == 3:
                values = values[levels.index(depth)]
            out.append(values[where])
        return {"dates": [str(d) for d in days], "values": numbers(out)}

    @app.get("/api/observations")
    def near(date: str, days: int = Query(5, ge=0, le=60), kinds: str = "argo"):
        parse_day(date)
        return insitu.near(date, days, tuple(kinds.split(",")))

    @app.get("/api/observations/{table}/{platform}/{cycle}")
    def observation(table: str, platform: str, cycle: int):
        """One profile with every reconstruction at the same place and day."""
        found = insitu.profile(table, platform, cycle)
        if found is None:
            raise HTTPException(404, "no such profile")
        day = np.datetime64(found["time"][:10])
        where = cell(found["lat"], found["lon"])
        found["compare"] = {}
        if where:
            for source in ("aquadepth", "glorys", "armor3d", "climatology"):
                values = fields.get("temperature", source, day)
                if values is not None:
                    found["compare"][source] = numbers(values[:, where[0], where[1]])
        found["bgc"] = insitu.bgc(platform, cycle)
        return found

    def asked(lat: float, lon: float, date: str):
        day, where = parse_day(date), cell(lat, lon)
        if where is None:
            raise HTTPException(404, "outside the project area")
        model = fields.model()
        if model is None:
            raise HTTPException(404, "no trained model yet")
        return model, day, where

    @app.get("/api/explain")
    def explain(lat: float, lon: float, date: str, depth: int):
        """Which inputs made the estimate at one point and depth what it is."""
        model, day, (i, j) = asked(lat, lon, date)
        levels = load_domain().depths_m
        if depth not in levels:
            raise HTTPException(422, f"depth must be one of {levels}")
        if not seafloor_mask()[levels.index(depth), i, j]:
            raise HTTPException(404, "no water at that point and depth")
        try:
            found = explanations.point(model, day, i, j, levels.index(depth))
        except RuntimeError as error:
            raise HTTPException(404, f"cannot explain {day}: {error}") from None
        return {"date": str(day), "depth": depth, "anomaly": round(found["anomaly"], 3),
                "integrated_gradients": found["integrated_gradients"], "shap": found["shap"],
                "window": found["window"], "map": numbers(found["map"]),
                "completeness_error": round(found["completeness_error"], 4)}

    @app.get("/api/attention")
    def attention(lat: float, lon: float, date: str):
        model, day, (i, j) = asked(lat, lon, date)
        try:
            found = explanations.looked_at(model, day, i, j)
        except RuntimeError as error:
            raise HTTPException(404, f"no inputs for {day}: {error}") from None
        return {"date": str(day), "floats": found["floats"],
                "basin": None if found["basin"] is None else numbers(found["basin"])}

    @app.get("/api/embedding")
    def embedding():
        return explanations.embedding_points()

    app.include_router(platform.router(fields))
    app.include_router(dap.router(fields))
    app.include_router(ogc.router(fields))
    app.include_router(assistant.router(fields))

    web = ROOT / "web" / "dist"
    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


app = create_app()
