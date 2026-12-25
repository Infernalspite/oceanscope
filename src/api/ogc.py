"""OGC Web Map Service (1.1.1 and 1.3.0) and Web Coverage Service (1.0.0) over every layer.

Layer names are `<variable>_<source>`. TIME is a date; ELEVATION is depth in metres, positive down.
WMS also takes COLORSCALERANGE=min,max, and STYLES names one of the viewer's palettes.
"""

import io
from xml.sax.saxutils import escape

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from PIL import Image

from api import palettes
from api.dap import dataset_name
from api.fields import BY_KEY, Fields
from oceandata.domain import load_domain
from oceantime import NOTICE, download

MAX_PIXELS = 2048
MERCATOR = 6378137.0
CRS = ("CRS:84", "EPSG:4326", "EPSG:3857")


class OgcError(Exception):
    def __init__(self, message: str, code: str = "InvalidParameterValue"):
        super().__init__(message)
        self.code = code


def _xml(text: str, media: str = "text/xml") -> Response:
    return Response('<?xml version="1.0" encoding="UTF-8"?>\n' + text, media_type=media)


def _edges() -> tuple[float, float, float, float]:
    domain = load_domain()
    half = float(domain.lat[1] - domain.lat[0]) / 2
    return (float(domain.lon[0]) - half, float(domain.lat[0]) - half,
            float(domain.lon[-1]) + half, float(domain.lat[-1]) + half)


def _to_mercator(lon, lat):
    return np.radians(lon) * MERCATOR, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * MERCATOR


class Services:
    def __init__(self, fields: Fields):
        self.fields = fields

    # ------------------------------------------------------------ shared
    def layer(self, name: str) -> tuple[str, str]:
        found = next((k for k in BY_KEY if dataset_name(*k) == name), None)
        if found is None or not self.fields.days(*found).size:
            raise OgcError(f"unknown layer {name}", "LayerNotDefined")
        return found

    def available(self) -> list[tuple]:
        return [(dataset_name(v, s), layer, self.fields.days(v, s)) for (v, s), layer in BY_KEY.items()
                if self.fields.days(v, s).size]

    def field(self, name: str, query: dict) -> tuple[str, np.ndarray]:
        """The (lat, lon) map a request asks for."""
        variable, source = self.layer(name)
        days = self.fields.days(variable, source)
        text = query.get("time", str(days.max()))
        try:
            day = np.datetime64(text[:10], "D")
        except ValueError:
            raise OgcError(f"not a date: {text}", "InvalidDimensionValue") from None
        values = self.fields.get(variable, source, day)
        if values is None:
            raise OgcError(f"no data on {day}", "InvalidDimensionValue")
        if values.ndim == 3:
            levels = load_domain().depths_m
            try:
                depth = abs(float(query.get("elevation", 0)))
            except ValueError:
                raise OgcError("ELEVATION must be a depth in metres", "InvalidDimensionValue") from None
            values = values[int(np.argmin(np.abs(np.asarray(levels) - depth)))]
        return variable, values

    def sample(self, values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Values at longitudes x and latitudes y (grids of the same shape), by the cell that holds them."""
        west, south, east, north = _edges()
        rows, columns = values.shape
        i = np.floor((y - south) / (north - south) * rows).astype(int)
        j = np.floor((x - west) / (east - west) * columns).astype(int)
        inside = (i >= 0) & (i < rows) & (j >= 0) & (j < columns)
        out = np.full(x.shape, np.nan, "float32")
        out[inside] = values[i[inside], j[inside]]
        return out

    # ------------------------------------------------------------ WMS
    def pixels(self, query: dict) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Longitude and latitude at the centre of every pixel of a GetMap request."""
        version = query.get("version", "1.3.0")
        crs = query.get("crs" if version >= "1.3" else "srs", "").upper()
        if crs not in CRS:
            raise OgcError(f"CRS must be one of {', '.join(CRS)}", "InvalidCRS")
        try:
            box = [float(v) for v in query["bbox"].split(",")]
            width, height = int(query["width"]), int(query["height"])
        except (KeyError, ValueError):
            raise OgcError("BBOX, WIDTH and HEIGHT are required") from None
        if len(box) != 4 or not (0 < width <= MAX_PIXELS and 0 < height <= MAX_PIXELS):
            raise OgcError(f"a box of four numbers and at most {MAX_PIXELS} pixels a side")
        if crs == "EPSG:4326" and version >= "1.3":
            box = [box[1], box[0], box[3], box[2]]  # latitude comes first in this case only
        west, south, east, north = box
        if not (east > west and north > south):
            raise OgcError("BBOX is empty")
        x = west + (np.arange(width) + 0.5) * (east - west) / width
        y = north - (np.arange(height) + 0.5) * (north - south) / height
        if crs == "EPSG:3857":
            x = np.degrees(x / MERCATOR)
            y = np.degrees(2 * np.arctan(np.exp(y / MERCATOR)) - np.pi / 2)
        xs, ys = np.meshgrid(x, y)
        return xs, ys, width, height

    def get_map(self, query: dict) -> Response:
        name = query.get("layers", "").split(",")[0]
        variable, values = self.field(name, query)
        xs, ys, _, _ = self.pixels(query)
        style = query.get("styles", "").split(",")[0]
        palette = style if style in palettes.PALETTES else palettes.default_palette(variable)
        try:
            low, high = (float(v) for v in query["colorscalerange"].split(","))
        except (KeyError, ValueError):
            low, high = palettes.default_range(values, variable)
        picture = palettes.colourise(self.sample(values, xs, ys), palette, low, high,
                                     variable.startswith("chlorophyll"))
        if query.get("transparent", "true").lower() != "true":
            picture[picture[..., 3] == 0] = (255, 255, 255, 255)
        buffer = io.BytesIO()
        Image.fromarray(picture, "RGBA").save(buffer, format="PNG")
        return Response(buffer.getvalue(), media_type="image/png")

    def feature_info(self, query: dict) -> Response:
        name = query.get("query_layers", query.get("layers", "")).split(",")[0]
        _, values = self.field(name, query)
        xs, ys, _, _ = self.pixels(query)
        try:
            column = int(query.get("i", query.get("x")))
            row = int(query.get("j", query.get("y")))
            lon, lat = float(xs[row, column]), float(ys[row, column])
        except (TypeError, ValueError, IndexError):
            raise OgcError("I and J must be a pixel of the map", "InvalidPoint") from None
        value = float(self.sample(values, np.array([lon]), np.array([lat]))[0])
        text = f"layer: {name}\nlatitude: {lat:.4f}\nlongitude: {lon:.4f}\nvalue: {value:.4f}\n"
        return Response(text, media_type="text/plain")

    def wms_capabilities(self, base: str) -> Response:
        west, south, east, north = _edges()
        levels = ",".join(str(z) for z in load_domain().depths_m)
        layers = []
        for name, layer, days in self.available():
            styles = "".join(f"<Style><Name>{p}</Name><Title>{p}</Title></Style>" for p in palettes.PALETTES)
            elevation = (f'<Dimension name="elevation" units="m" default="0">{levels}</Dimension>'
                         if layer.has_depth else "")
            layers.append(
                f'<Layer queryable="1"><Name>{name}</Name><Title>{escape(layer.label)}</Title>'
                + "".join(f"<CRS>{c}</CRS>" for c in CRS)
                + f"<EX_GeographicBoundingBox><westBoundLongitude>{west}</westBoundLongitude>"
                f"<eastBoundLongitude>{east}</eastBoundLongitude><southBoundLatitude>{south}</southBoundLatitude>"
                f"<northBoundLatitude>{north}</northBoundLatitude></EX_GeographicBoundingBox>"
                f'<BoundingBox CRS="CRS:84" minx="{west}" miny="{south}" maxx="{east}" maxy="{north}"/>'
                f'<Dimension name="time" units="ISO8601" default="{days.max()}">{days.min()}/{days.max()}/P1D'
                f"</Dimension>{elevation}{styles}</Layer>")
        link = (f'<DCPType><HTTP><Get><OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'xlink:href="{escape(base)}?"/></Get></HTTP></DCPType>')
        return _xml(
            '<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms">'
            f"<Service><Name>WMS</Name><Title>OceanScope</Title><Abstract>{escape(NOTICE)}</Abstract></Service>"
            f"<Capability><Request><GetCapabilities><Format>text/xml</Format>{link}</GetCapabilities>"
            f"<GetMap><Format>image/png</Format>{link}</GetMap>"
            f"<GetFeatureInfo><Format>text/plain</Format>{link}</GetFeatureInfo></Request>"
            "<Exception><Format>XML</Format></Exception>"
            f"<Layer><Title>OceanScope</Title>{''.join(layers)}</Layer></Capability></WMS_Capabilities>")

    # ------------------------------------------------------------ WCS 1.0.0
    def wcs_capabilities(self, base: str) -> Response:
        west, south, east, north = _edges()
        offers = "".join(
            f"<CoverageOfferingBrief><name>{name}</name><label>{escape(layer.label)}</label>"
            f'<lonLatEnvelope srsName="urn:ogc:def:crs:OGC:1.3:CRS84"><gml:pos>{west} {south}</gml:pos>'
            f"<gml:pos>{east} {north}</gml:pos><gml:timePosition>{days.min()}</gml:timePosition>"
            f"<gml:timePosition>{days.max()}</gml:timePosition></lonLatEnvelope></CoverageOfferingBrief>"
            for name, layer, days in self.available())
        link = (f'<DCPType><HTTP><Get><OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'xlink:href="{escape(base)}?"/></Get></HTTP></DCPType>')
        return _xml(
            '<WCS_Capabilities version="1.0.0" xmlns="http://www.opengis.net/wcs" '
            'xmlns:gml="http://www.opengis.net/gml">'
            f"<Service><name>WCS</name><label>OceanScope</label><description>{escape(NOTICE)}</description>"
            "<fees>NONE</fees><accessConstraints>NONE</accessConstraints></Service>"
            f"<Capability><Request><GetCapabilities>{link}</GetCapabilities>"
            f"<DescribeCoverage>{link}</DescribeCoverage><GetCoverage>{link}</GetCoverage></Request></Capability>"
            f"<ContentMetadata>{offers}</ContentMetadata></WCS_Capabilities>")

    def describe(self, query: dict) -> Response:
        name = query.get("coverage", "")
        variable, source = self.layer(name)
        layer, days = BY_KEY[(variable, source)], self.fields.days(variable, source)
        domain = load_domain()
        west, south, east, north = _edges()
        step = float(domain.lat[1] - domain.lat[0])
        depths = ""
        if layer.has_depth:
            values = "".join(f"<singleValue>{z}</singleValue>" for z in domain.depths_m)
            depths = (f"<axisDescription><AxisDescription><name>depth</name><label>depth (m)</label>"
                      f"<values>{values}</values></AxisDescription></axisDescription>")
        return _xml(
            '<CoverageDescription version="1.0.0" xmlns="http://www.opengis.net/wcs" '
            'xmlns:gml="http://www.opengis.net/gml">'
            f"<CoverageOffering><name>{name}</name><label>{escape(layer.label)}</label>"
            f'<domainSet><spatialDomain><gml:Envelope srsName="EPSG:4326"><gml:pos>{west} {south}</gml:pos>'
            f"<gml:pos>{east} {north}</gml:pos></gml:Envelope>"
            f'<gml:RectifiedGrid dimension="2"><gml:limits><gml:GridEnvelope><gml:low>0 0</gml:low>'
            f"<gml:high>{domain.lon.size - 1} {domain.lat.size - 1}</gml:high></gml:GridEnvelope></gml:limits>"
            f"<gml:axisName>x</gml:axisName><gml:axisName>y</gml:axisName>"
            f"<gml:origin><gml:pos>{float(domain.lon[0])} {float(domain.lat[0])}</gml:pos></gml:origin>"
            f"<gml:offsetVector>{step} 0</gml:offsetVector><gml:offsetVector>0 {step}</gml:offsetVector>"
            "</gml:RectifiedGrid></spatialDomain>"
            f"<temporalDomain><timePeriod><beginPosition>{days.min()}</beginPosition>"
            f"<endPosition>{days.max()}</endPosition></timePeriod></temporalDomain></domainSet>"
            f"<rangeSet><RangeSet><name>{variable}</name><label>{escape(layer.units)}</label>{depths}"
            "</RangeSet></rangeSet>"
            "<supportedCRSs><requestResponseCRSs>EPSG:4326</requestResponseCRSs></supportedCRSs>"
            "<supportedFormats><formats>NetCDF</formats></supportedFormats>"
            "</CoverageOffering></CoverageDescription>")

    def get_coverage(self, query: dict) -> Response:
        name = query.get("coverage", "")
        variable, source = self.layer(name)
        if query.get("format", "netcdf").lower() not in ("netcdf", "application/netcdf", "application/x-netcdf"):
            raise OgcError("the only format is NetCDF", "InvalidFormat")
        box = None
        if "bbox" in query:
            try:
                west, south, east, north = (float(v) for v in query["bbox"].split(",")[:4])
            except ValueError:
                raise OgcError("BBOX must be minlon,minlat,maxlon,maxlat") from None
            box = (south, north, west, east)
        text = query.get("time", str(self.fields.days(variable, source).max()))
        try:
            first, _, last = text.partition("/")
            start = np.datetime64(first[:10], "D")
            end = np.datetime64((last.split("/")[0] or first)[:10], "D")
        except ValueError:
            raise OgcError(f"not a time: {text}", "InvalidDimensionValue") from None
        if not 0 <= (end - start).astype(int) <= 100:
            raise OgcError("TIME may cover at most 101 days")
        depths = None
        if "depth" in query or "elevation" in query:
            levels = load_domain().depths_m
            asked = query.get("depth", query.get("elevation"))
            try:
                depths = [levels[int(np.argmin(np.abs(np.asarray(levels) - abs(float(v)))))]
                          for v in asked.split(",")]
            except ValueError:
                raise OgcError("DEPTH must be metres", "InvalidDimensionValue") from None
        try:
            ds = download.cube(lambda day: self.fields.get(variable, source, day),
                               np.arange(start, end + 1), variable, source, depths, box)
        except (LookupError, ValueError) as error:
            raise OgcError(str(error)) from None
        return Response(download.to_netcdf(ds), media_type="application/x-netcdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}_{start}_{end}.nc"'})


def router(fields: Fields) -> APIRouter:
    services = Services(fields)
    routes = APIRouter()

    def handle(service: str, request: Request) -> Response:
        query = {k.lower(): v for k, v in request.query_params.items()}
        wanted = query.get("request", "").lower()
        base = str(request.url).split("?")[0]
        actions = {
            "wms": {"getcapabilities": lambda: services.wms_capabilities(base),
                    "getmap": lambda: services.get_map(query), "getfeatureinfo": lambda: services.feature_info(query)},
            "wcs": {"getcapabilities": lambda: services.wcs_capabilities(base),
                    "describecoverage": lambda: services.describe(query),
                    "getcoverage": lambda: services.get_coverage(query)},
        }[service]
        try:
            if wanted not in actions:
                raise OgcError(f"REQUEST must be one of {', '.join(actions)}", "OperationNotSupported")
            return actions[wanted]()
        except OgcError as error:
            return _xml(f'<ServiceExceptionReport version="1.3.0"><ServiceException code="{error.code}">'
                        f"{escape(str(error))}</ServiceException></ServiceExceptionReport>")
        except HTTPException as error:
            return _xml("<ServiceExceptionReport><ServiceException>"
                        f"{escape(str(error.detail))}</ServiceException></ServiceExceptionReport>")

    @routes.get("/wms")
    def wms(request: Request):
        return handle("wms", request)

    @routes.get("/wcs")
    def wcs(request: Request):
        return handle("wcs", request)

    return routes
