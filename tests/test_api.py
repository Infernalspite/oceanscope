"""The service, run for real on a local port against the synthetic ocean."""

import threading
import time

import numpy as np
import pytest
import requests
import uvicorn

from api.app import create_app
from api.fields import Fields


@pytest.fixture(scope="module")
def server(world):
    from api import app as module
    from api import fields as fields_module
    from api import observations

    patch = pytest.MonkeyPatch()
    from conftest import small_domain, small_water

    for target in (module, fields_module):
        patch.setattr(target, "load_domain", small_domain)
        patch.setattr(target, "seafloor_mask", small_water)
    folder = world.root / "profiles"
    folder.mkdir(exist_ok=True)
    world.profiles.to_parquet(folder / "argo.parquet", index=False)
    patch.setattr(observations.profiles, "PROFILES", folder)
    patch.setattr(fields_module, "PREDICTIONS", world.root / "predictions")

    config = uvicorn.Config(create_app(Fields()), host="127.0.0.1", port=8791, log_level="error")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(100):
        if running.started:
            break
        time.sleep(0.1)
    yield "http://127.0.0.1:8791"
    running.should_exit = True
    thread.join(timeout=10)
    patch.undo()


def get(server, path, **params):
    response = requests.get(server + path, params=params, timeout=60)
    response.raise_for_status()
    return response


def test_meta_and_fields(server, world):
    meta = get(server, "/api/meta").json()
    assert len(meta["depths"]) == 15 and len(meta["lat"]) == 12
    assert {("temperature", "glorys"), ("sst", "ostia")} <= {(x["variable"], x["source"]) for x in meta["layers"]}

    response = get(server, "/api/field", variable="temperature", source="glorys", date="2021-03-05")
    shape = tuple(int(v) for v in response.headers["X-Shape"].split(","))
    values = np.frombuffer(response.content, "<f4").reshape(shape)
    assert shape == (15, 12, 16)
    assert np.allclose(values, world.fields[2021]["thetao"][63], equal_nan=True, atol=2e-3)

    slab = get(server, "/api/field", variable="temperature", source="glorys", date="2021-03-05", depth=100)
    assert slab.headers["X-Shape"] == "12,16"


def test_point_section_series_and_observations(server):
    point = get(server, "/api/point", lat=11.6, lon=61.0, date="2021-03-05").json()
    assert len(point["series"]["glorys"]) == 15 and point["series"]["glorys"][0] is not None

    section = get(server, "/api/section", lat0=10.5, lon0=60.2, lat1=12.5, lon1=63.8, date="2021-03-05",
                  points=20).json()
    assert len(section["distance_km"]) == 20 and len(section["values"]) == 15

    series = get(server, "/api/timeseries", lat=11.6, lon=61.0, start="2021-03-01", end="2021-03-10").json()
    assert len(series["values"]) == 10

    found = get(server, "/api/observations", date="2021-06-15", days=20).json()
    assert found and found[0]["kind"] == "argo"
    one = found[0]
    profile = get(server, f"/api/observations/{one['table']}/{one['platform']}/{one['cycle']}").json()
    assert len(profile["temperature"]) == 15 and "glorys" in profile["compare"]


def test_errors_are_reported(server):
    for params, status in (({"variable": "temperature", "source": "glorys", "date": "1980-01-01"}, 404),
                           ({"variable": "nothing", "source": "glorys", "date": "2021-01-01"}, 404),
                           ({"variable": "temperature", "source": "glorys", "date": "soon"}, 422)):
        assert requests.get(server + "/api/field", params=params, timeout=30).status_code == status
