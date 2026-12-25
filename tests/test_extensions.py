"""Salinity, chlorophyll and any-depth temperature, trained on the synthetic ocean and served."""

import shutil
import threading
import time

import numpy as np
import pandas as pd
import pytest
import requests
import uvicorn

from api import app as app_module
from api import dap, ogc, platform, uploads
from api import fields as fields_module
from api.fields import Fields
from aquadepth import baselines, continuous, data, extensions, registry, targets
from conftest import YEARS, small_domain, small_water
from oceandata import process, profiles

URL = "http://127.0.0.1:8795"
DAY = "2021-04-09"
CNN = {"width": 16, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1, "steps_per_epoch": 80,
       "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}
quiet = lambda *_: None


def quantities(fields: dict, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Salinity and chlorophyll that depend on the surface temperature and sea level of the day."""
    found = fields[year]
    days = found["days"].size
    season = np.cos(2 * np.pi * np.arange(days) / 365.25)[:, None, None]
    sst = (found["sst"] - (28 + 2 * season))[:, None]
    sla = found["sla"][:, None]
    depth = np.asarray(small_domain().depths_m, "float64")[None, :, None, None]
    salinity = 35 + 0.5 * sst * np.exp(-depth / 60) + 3 * sla * np.exp(-((depth - 100) / 80) ** 2)
    chlorophyll = 10 ** (-0.6 - depth / 200 + 0.3 * sst * np.exp(-depth / 60))
    wet = small_water()[None]
    return (np.where(wet, salinity, np.nan).astype("float32"),
            np.where(wet, chlorophyll, np.nan).astype("float32"))


def float_table(world) -> pd.DataFrame:
    """The synthetic floats, with the salinity and chlorophyll of their day and place."""
    table = world.profiles.copy()
    made = {year: quantities(world.fields, year) for year in YEARS}
    domain = small_domain()
    names = [f"{short}{z}" for short in ("s", "chl") for z in domain.depths_m]
    values = np.full((len(table), len(names)), np.nan)
    for row, (when, lat, lon) in enumerate(zip(table.time, table.lat, table.lon)):
        year = when.year
        day = int((np.datetime64(when, "D") - world.fields[year]["days"][0]).astype(int))
        i, j = round((lat - domain.lat[0]) / 0.25), round((lon - domain.lon[0]) / 0.25)
        values[row] = np.concatenate([made[year][0][day, :, i, j], made[year][1][day, :, i, j]])
    return pd.concat([table.drop(columns=[n for n in names if n in table]),
                      pd.DataFrame(values, columns=names, index=table.index)], axis=1)


@pytest.fixture(scope="module")
def extended(world):
    """The world with salinity and chlorophyll, and all three extensions trained. Undone afterwards."""
    patch = pytest.MonkeyPatch()
    chosen = baselines.MODELS / "default.json"
    before = chosen.read_text(encoding="utf-8") if chosen.exists() else None
    for year in YEARS:
        salinity, chlorophyll = quantities(world.fields, year)
        world.store("glorys_so", year, {"so": salinity})
        world.store("bgc_chl", year, {"chl": chlorophyll})
    table = float_table(world)

    stand_in = profiles.load_profiles

    def load(sources=("argo",), start=None, end=None, folder=None):
        if folder is not None:
            return stand_in(sources, start, end, folder)
        chosen = (table.time >= pd.Timestamp(start or "1990-01-01")) & (
            table.time < pd.Timestamp(end or "2100-01-01") + pd.Timedelta(days=1))
        return table[chosen].reset_index(drop=True)

    patch.setattr(profiles, "load_profiles", load)

    for name in extensions.NAMES:
        extensions.train(name, log=quiet, **CNN)
    backbone = registry.families()["cnn"](0, "cnn_backbone", **CNN)
    cubes = backbone.cubes([2010, 2011])
    backbone.fit(cubes, cubes.days(), log=quiet)
    registry.set_default("cnn", backbone.path().name)
    decoder = continuous.Continuous(backbone, held_out=75).fit(cubes, cubes.days(), steps=300, cells=512, log=quiet)
    decoder.save()
    yield backbone, decoder

    patch.undo()
    for year in YEARS:
        for source in ("glorys_so", "bgc_chl"):
            shutil.rmtree(process.store_path(source, year))
    for name in extensions.NAMES:
        (baselines.MODELS / extensions.model_file(name)).unlink(missing_ok=True)
        targets.stats_path(name).unlink(missing_ok=True)
        targets.meta_path(name).unlink(missing_ok=True)
    (baselines.MODELS / "continuous.pt").unlink(missing_ok=True)
    if before is None:
        chosen.unlink(missing_ok=True)
    else:
        chosen.write_text(before, encoding="utf-8")


@pytest.mark.parametrize("name", extensions.NAMES)
def test_reconstruction_beats_the_climatology(extended, name):
    model = extensions.load(name)
    assert targets.current(name) and targets.fitted_years(name) == [2010, 2011]
    cubes = model.cubes([2010, 2011])
    assert cubes.quantity == name and cubes.stats["meta"]["years"]["target"] == [2010, 2011]
    assert cubes.stats["target_std"][0] < 2  # the spread of this quantity, not of temperature
    assert not np.allclose(cubes.stats["target_std"], data.statistics()["target_std"])
    table = extensions.evaluate(name, model, "validation")
    assert table.n.sum() > 1000 and table.skill[0] > 0.3
    extensions.write_report({name: table}, "validation")


def test_temperature_at_any_depth(extended, cubes):
    _, decoder = extended
    check_days = cubes.validation.split_days("validation")[::30]
    result = decoder.check(cubes.validation, check_days, 75)
    assert result["decoder"] < 1.0 and np.isfinite(result["linear"])
    depths = [0, 37, 75, 1000]
    field = decoder.temperature(cubes.validation, DAY, depths)
    assert field.shape == (4, 12, 16) and np.isnan(field[:, 0]).all() and np.isfinite(field[:3, 1:]).all()
    # row 1 is a shelf: water at 75 m, sea floor above 1000 m
    assert np.isnan(field[3, 1]).all() and np.isfinite(field[2, 1]).all() and np.isfinite(field[3, 2:]).all()
    column = decoder.temperature(cubes.validation, DAY, depths, (5, 5))[:, 5, 5]
    np.testing.assert_allclose(column, field[:, 5, 5], rtol=1e-5)
    with pytest.raises(ValueError, match="between 0 and"):
        decoder.anomaly(cubes.validation, DAY, [1500])
    again = continuous.Continuous.load()
    np.testing.assert_allclose(again.temperature(cubes.validation, DAY, depths, (5, 5))[:, 5, 5], column, rtol=1e-5)


def test_served_and_retired_with_its_network(extended, world):
    backbone, _ = extended
    patch = pytest.MonkeyPatch()
    for target in (app_module, fields_module, platform, dap, ogc, uploads):
        patch.setattr(target, "load_domain", small_domain, raising=False)
        patch.setattr(target, "seafloor_mask", small_water, raising=False)
    running = uvicorn.Server(uvicorn.Config(app_module.create_app(Fields()), host="127.0.0.1", port=8795,
                                            log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(100):
        if running.started:
            break
        time.sleep(0.1)
    try:
        layers = {(x["variable"], x["source"]) for x in requests.get(URL + "/api/meta", timeout=60).json()["layers"]}
        assert {("salinity", "aquadepth"), ("chlorophyll", "aquadepth")} <= layers
        for variable, low, high in (("salinity", 30, 40), ("chlorophyll", 0.0, 5.0)):
            answer = requests.get(URL + "/api/field", timeout=60,
                                  params={"variable": variable, "source": "aquadepth", "date": DAY, "depth": 50})
            assert answer.status_code == 200, answer.text
            values = np.frombuffer(answer.content, "<f4")
            assert values.size == 12 * 16 and low < np.nanmin(values) <= np.nanmax(values) < high
        where = {"lat": float(small_domain().lat[5]), "lon": float(small_domain().lon[5]), "date": DAY, "step": 25}
        column = requests.get(URL + "/api/continuous", params=where, timeout=60)
        assert column.status_code == 200, column.text
        assert column.json()["depths"][:3] == [0, 25, 50] and None not in column.json()["temperature"]
    finally:
        running.should_exit = True
        thread.join(timeout=10)
        patch.undo()

    # once the network is trained again, the decoder made for the old weights is no longer used
    backbone.network.heads.read.bias.data += 0.5
    backbone.save()
    assert continuous.Continuous.load() is None
