"""The platform services, run for real on a local port against the synthetic ocean."""

import io
import threading
import time

import netCDF4
import numpy as np
import pandas as pd
import pytest
import requests
import uvicorn
import xarray as xr
from PIL import Image

from api import app as app_module
from api import dap, ogc, palettes, platform, uploads
from api import fields as fields_module
from api.fields import Fields
from aquadepth import train
from conftest import small_domain, small_water
from oceananomaly import baseline
from oceandata import db, readers
from oceandata.runner import ROOT
from oceantime import NOTICE

URL = "http://127.0.0.1:8793"
DAY = "2021-04-09"
CNN = {"width": 8, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1, "steps_per_epoch": 10,
       "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}


def tracks():
    times = pd.date_range("2021-05-10", periods=3, freq="12h")
    return pd.DataFrame({"sid": "TEST", "name": "TESTSTORM", "season": 2021, "time": times,
                         "lat": [11.0, 11.5, 12.0], "lon": [61.0, 62.0, 63.0], "wind_kt": [40.0, 55.0, 60.0],
                         "pressure_hpa": 985.0, "basin": "AS"})


@pytest.fixture(scope="module")
def service(world, tmp_path_factory):
    patch = pytest.MonkeyPatch()
    for target in (app_module, fields_module, platform, dap, ogc, uploads):
        patch.setattr(target, "load_domain", small_domain, raising=False)
        patch.setattr(target, "seafloor_mask", small_water, raising=False)
    patch.setattr(uploads, "FOLDER", tmp_path_factory.mktemp("uploads"))
    plugins = tmp_path_factory.mktemp("plugins")
    (plugins / "pipes.py").write_text(
        "import pandas as pd\n"
        "from oceandata.readers import Upload, register\n\n\n"
        "@register\nclass Pipes:\n    suffixes = ('.pipe',)\n\n"
        "    def read(self, path):\n"
        "        table = pd.read_csv(path, sep='|')\n"
        "        return Upload('profiles', profiles=table.assign(time=pd.NaT, platform='p'))\n", encoding="utf-8")
    patch.setattr(readers, "PLUGINS", plugins)
    patch.setattr(readers, "READERS", list(readers.READERS))
    patch.setattr(db, "read_cyclones", tracks)
    fields = Fields()
    config = uvicorn.Config(app_module.create_app(fields), host="127.0.0.1", port=8793, log_level="error")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(100):
        if running.started:
            break
        time.sleep(0.1)
    yield fields
    running.should_exit = True
    thread.join(timeout=10)
    patch.undo()


def get(path, status=200, **params):
    response = requests.get(URL + path, params=params, timeout=60)
    assert response.status_code == status, response.text[:400]
    return response


def truth(world, day=DAY):
    found = world.fields[int(day[:4])]
    return found["thetao"][int((np.datetime64(day) - found["days"][0]).astype(int))]


def test_derived_layers_series_and_downloads(world, service):
    names = {(layer["variable"], layer["source"]) for layer in get("/api/meta").json()["layers"]}
    assert ("d20", "glorys") in names and ("tchp", "climatology") in names
    assert ("events", "glorys") not in names and ("uncertainty", "aquadepth") not in names
    d20 = get("/api/field", variable="d20", source="glorys", date=DAY)
    assert d20.headers["X-Shape"] == "12,16"
    found = get("/api/series", region="north_indian", start="2021-04-01", end="2021-04-10", depth=100).json()
    assert len(found["values"]) == 10 and found["normal"][0] is not None
    get("/api/series", 422, region="nowhere", start="2021-04-01", end="2021-04-02")

    cut = get("/api/download", variable="temperature", source="glorys", start=DAY, end="2021-04-10", depth=100,
              south=10.5, north=11.5, west=60.5, east=61.5)
    assert cut.headers["content-disposition"].endswith('.nc"')
    with netCDF4.Dataset("cut.nc", memory=cut.content) as ds:
        assert ds["temperature"].shape == (2, 1, 4, 4) and ds.Conventions == "CF-1.8"
    text = get("/api/download", variable="sst", source="ostia", start=DAY, format="csv").text
    assert text.startswith(f"# {NOTICE}") and len(pd.read_csv(io.StringIO(text), comment="#")) == 11 * 16
    get("/api/download", 422, variable="temperature", source="glorys", start="2020-01-01", end="2021-12-31")


def test_opendap_is_read_by_netcdf(world, service):
    days = np.unique(service.days("temperature", "glorys"))
    with netCDF4.Dataset(f"{URL}/dap/temperature_glorys") as ds:
        assert ds["temperature"].dimensions == ("time", "depth", "lat", "lon")
        assert len(ds["time"]) == len(days) and ds["depth"][7] == 100
        k = int(np.flatnonzero(days == np.datetime64(DAY))[0])
        values = ds["temperature"][k, 7, 2:8, 3:12:2]
        np.testing.assert_allclose(np.ma.filled(values, np.nan), truth(world)[7, 2:8, 3:12:2], atol=0.02)
        assert np.ma.is_masked(ds["temperature"][k, 0, 0, 0])  # land
        assert ds["temperature"].units == "degree_C"
    assert any(entry["name"] == "d20_glorys" for entry in get("/dap").json())
    assert "Float32 temperature[time = 1]" in get("/dap/temperature_glorys.dds?temperature[0][0][0:11][0:15]").text
    get("/dap/temperature_glorys.dods?temperature[0:999][0][0][0]", 413)
    get("/dap/nothing_here.dds", 404)


def test_web_map_and_coverage_services(world, service):
    text = get("/wms", service="WMS", request="GetCapabilities").text
    assert "<Name>temperature_glorys</Name>" in text and 'name="elevation"' in text
    query = {"service": "WMS", "version": "1.3.0", "request": "GetMap", "layers": "temperature_glorys",
             "crs": "CRS:84", "bbox": "60,10,64,13", "width": 64, "height": 48, "format": "image/png",
             "time": DAY, "elevation": 100}
    picture = np.asarray(Image.open(io.BytesIO(get("/wms", **query).content)).convert("RGBA"))
    assert picture.shape == (48, 64, 4) and picture[0, 0, 3] == 255
    assert picture[-1, 0, 3] == 0  # the southern row of the synthetic ocean is land
    swapped = query | {"crs": "EPSG:4326", "bbox": "10,60,13,64"}
    assert get("/wms", **swapped).content == get("/wms", **query).content  # latitude first in 1.3.0
    mercator = query | {"crs": "EPSG:3857", "bbox": "6679169,1118889,7124447,1459732"}
    assert get("/wms", **mercator).headers["content-type"] == "image/png"
    value = get("/wms", **(query | {"request": "GetFeatureInfo", "query_layers": "temperature_glorys",
                                    "i": 20, "j": 10})).text
    assert "value: " in value
    assert "LayerNotDefined" in get("/wms", **(query | {"layers": "nothing"})).text

    assert "temperature_glorys" in get("/wcs", service="WCS", request="GetCapabilities").text
    assert "<name>depth</name>" in get("/wcs", request="DescribeCoverage", coverage="temperature_glorys").text
    content = get("/wcs", request="GetCoverage", coverage="temperature_glorys", time=DAY, depth=100,
                  bbox="60,10,62,12", format="NetCDF").content
    with netCDF4.Dataset("coverage.nc", memory=content) as ds:
        assert ds["temperature"].shape == (1, 1, 8, 8)


def test_palettes_match_the_viewer():
    source = (ROOT / "web" / "src" / "color.ts").read_text(encoding="utf-8")
    for name, stops in palettes.PALETTES.items():
        line = next(row for row in source.splitlines() if row.strip().startswith(f"{name}: ["))
        numbers = [int(v) for v in line.split(":", 1)[1].replace("[", " ").replace("]", " ").replace(",", " ").split()]
        assert numbers == [v for stop in stops for v in stop], name


def test_cyclones_and_tours(world, service):
    listed = get("/api/cyclones", first=2021).json()
    assert listed[0]["name"] == "TESTSTORM" and listed[0]["class"] == "Severe cyclonic storm"
    storm = get("/api/cyclones/TEST").json()
    assert storm["frames"][0]["position"] is None and len(storm["track"]) == 3
    impact = get("/api/cyclones/TEST/impact").json()
    assert impact["summary"]["cells"] > 0 and len(impact["maps"]["sst_change"]) == 12 * 16
    get("/api/cyclones/NOPE", 404)
    assert get("/api/tours").json()[0]["steps"]


def test_uploads(world, service):
    table = "station,latitude,longitude,depth,temperature\nA,11,61,0,29.1\nA,11,61,50,27.0\nB,12,62,0,28.5\n"
    sent = requests.post(f"{URL}/api/uploads", params={"name": "cast.csv"}, data=table.encode(), timeout=30)
    assert sent.status_code == 200, sent.text
    meta = sent.json()
    assert meta["kind"] == "profiles" and meta["platforms"] == 2 and "temperature" in meta["variables"]
    profiles = get(f"/api/uploads/{meta['id']}/profiles").json()
    assert profiles[0]["values"]["temperature"] == [29.1, 27.0]

    domain = small_domain()
    grid = xr.Dataset({"sst": (("latitude", "longitude"), np.full((domain.lat.size, domain.lon.size), 27.0))},
                      coords={"latitude": domain.lat, "longitude": domain.lon})
    content = bytes(grid.to_netcdf(engine="scipy"))
    sent = requests.post(f"{URL}/api/uploads", params={"name": "mine.nc"}, data=content, timeout=30)
    assert sent.status_code == 200, sent.text
    identity = sent.json()["id"]
    field = get(f"/api/uploads/{identity}/field", variable="sst")
    np.testing.assert_allclose(np.frombuffer(field.content, "<f4"), 27.0)

    piped = requests.post(f"{URL}/api/uploads", params={"name": "a.pipe"}, data=b"lat|lon|depth|salinity\n11|61|0|35",
                          timeout=30)
    assert piped.status_code == 200, piped.text  # read by the plug-in
    for name, body in (("virus.exe", b"MZ"), ("empty.csv", b""), ("broken.nc", b"not a netcdf file")):
        refused = requests.post(f"{URL}/api/uploads", params={"name": name}, data=body, timeout=30)
        assert refused.status_code == 422, name
    foreign = requests.post(f"{URL}/api/uploads", params={"name": "x.csv"}, data=table.encode(),
                            headers={"Origin": "http://elsewhere.example"}, timeout=30)
    assert foreign.status_code == 403
    assert len(get("/api/uploads").json()) == 3
    get("/api/uploads/000000000000/profiles", 404)


def test_model_layers_trust_and_anomalies(world, cubes, service):
    model = train.GridModel(seed=0, variant="platform", **CNN)
    model.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    service._model = model
    try:
        baseline.build([2010, 2011], log=lambda *_: None)
        names = {(layer["variable"], layer["source"]) for layer in get("/api/meta").json()["layers"]}
        assert ("temperature", "aquadepth") in names and ("events", "glorys") in names
        status = get("/api/field", variable="events", source="glorys", date=DAY)
        assert status.headers["X-Shape"] == "12,16"
        found = get("/api/anomalies", date=DAY, source="glorys", detector="zscore").json()
        assert found["status"]["normal"] > 0 and set(found["heatwave"]) == {"0 m", "50 m", "100 m", "200 m"}
        get("/api/anomalies", 422, date=DAY, detector="nothing")
        trust = get("/api/trust", lat=11.5, lon=62.0, date=DAY).json()
        assert len(trust["depths"]) == 15 and trust["interval"] is None and trust["nearest_float"]["km"] >= 0
        explained = get("/api/explain", lat=11.5, lon=62.0, date=DAY, depth=100).json()
        assert set(explained["shap"]) == {"sst", "sla", "wind_u"} and len(explained["map"]) == 12
        best = get("/api/nextfloat", date=DAY).json()["best"]
        assert best and {"lat", "lon", "gain"} <= set(best[0])
    finally:
        service._model = None
