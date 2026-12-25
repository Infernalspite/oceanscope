"""Derived products, history, cyclones, indicators, next float, downloads and reports."""

import io

import netCDF4
import numpy as np
import pandas as pd

from aquadepth import baselines, correction, data
from conftest import small_domain, small_water
from modelmatch import evaluate as floats
from oceandata.domain import load_domain
from oceantime import NOTICE, check, cyclones, design, download, fisheries, history, products, reports

quiet = lambda *_: None


def truth(world):
    """`get(day)` of the synthetic temperature itself."""

    def get(day):
        day = np.datetime64(day, "D")
        year = int(str(day)[:4])
        if year not in world.fields:
            return None
        found = world.fields[year]
        return found["thetao"][int((day - found["days"][0]).astype(int))]

    return get


def normal(day):
    return data.evaluate_cycle(data.statistics()["target_cycle"], np.array([day], "datetime64[D]"))[0]


def test_history(world, cubes):
    get = truth(world)
    days = np.arange("2021-06-01", "2021-06-11", dtype="datetime64[D]")
    mask = history.region_mask("arabian_sea")
    assert mask.sum() == small_water()[0].sum()
    found = history.series(get, days, "north_indian", "temperature", 100)
    assert len(found) == 10 and abs(found.value[0] - np.nanmean(get(days[0])[7][mask])) < 0.2
    table = history.seasons(get, normal, [2021], "arabian_sea", every=15)
    assert set(table.season) == {"winter_monsoon", "spring_intermonsoon", "summer_monsoon", "autumn_intermonsoon"}
    assert table.anomaly.abs().max() < 1.5
    change = history.compare(get, ("2021-01-01", "2021-01-10"), ("2021-07-01", "2021-07-10"))
    assert change.shape == (15, 12, 16) and np.nanmean(change[0]) < -2  # the synthetic summer is colder
    assert history.mean_profile(get, days, "north_indian").shape == (15,)
    maps = products.compute(get(days[0]), names=["ohc300", "d20"])
    assert np.isnan(maps["ohc300"][0]).all() and np.isfinite(maps["ohc300"][3:]).all()


def storm(day="2021-06-10"):
    times = pd.date_range(day, periods=4, freq="6h")
    return pd.DataFrame({"sid": "TEST", "name": "TEST", "season": 2021, "time": times, "lat": [10.9, 11.2, 11.6, 12.0],
                         "lon": [60.6, 61.4, 62.2, 63.0], "wind_kt": [35.0, 50.0, 70.0, 66.0],
                         "pressure_hpa": 980.0, "basin": "AS"})


def test_cyclones(world, cubes):
    get = truth(world)

    def cooled(day):
        field = get(day).copy()
        if np.datetime64(day, "D") > np.datetime64("2021-06-10"):
            field[:5] -= 2.0
        return field

    listed = cyclones.storms(storm(), first=2000)
    assert listed.iloc[0]["class"] == "Very severe cyclonic storm"
    path = cyclones.track("TEST", storm())
    mask, passed = cyclones.footprint(path, 100)
    assert mask.any() and not mask[0].any() and set(passed[mask].astype(str)) == {"2021-06-10"}
    found = cyclones.impact(cooled, path, radius_km=100)
    assert -3 < found["summary"]["mean_sst_change"] < -1
    assert found["summary"]["mean_tchp_change"] < 0 and found["summary"]["cells"] == int(mask.sum())
    frames = cyclones.replay(path, before=2, after=3)
    assert len(frames) == 6 and frames[0]["position"] is None and frames[2]["position"]["wind_kt"] == 70


def test_fisheries_and_next_float(world, cubes):
    domain = small_domain()
    sst = 28 + 0.5 * np.arange(domain.lat.size)[:, None] * np.ones(domain.lon.size)
    front = fisheries.front_strength(sst)
    np.testing.assert_allclose(front, 100 * 0.5 / (0.25 * 111.2), rtol=1e-4)
    depths = np.asarray(domain.depths_m, "float64")
    column = (30 - 0.08 * np.minimum(depths, 300))[:, None, None]
    # between 28 and 18 degrees lies 25 m to 150 m
    assert abs(fisheries.band_thickness(column)[0, 0] - 125) < 1e-3
    hot = np.full((100, 12, 16), 30.0)
    weeks = fisheries.degree_heating_weeks(hot, np.full((12, 16), 28.5))
    assert abs(np.nanmean(weeks) - 84 * 1.5 / 7) < 1e-3
    assert fisheries.warmest_month().shape == (12, 16)

    spread = np.where(small_water()[0], 0.5, np.nan)
    seen = pd.DataFrame({"lat": [10.4, 10.6, 10.9], "lon": [60.2, 60.4, 60.3], "age_days": [0, 1, 2]})
    chosen = design.next_float(spread, seen, length_km=80)
    best = chosen["best"][0]
    assert best["lon"] > 62 and chosen["gain"].shape == (12, 16)  # far from the floats already there
    assert np.isfinite(design.typical_error()[5, 5])


class Floats(baselines.Climatology):
    variant = "climatology"

    def cubes(self, years):
        return data.Cubes(years)


def test_data_denial(world, cubes):
    model = Floats()
    samples = floats.argo_samples("validation")
    for z in load_domain().depths_m:
        samples[f"t{z}"] += 1.0  # the model is a degree too cold everywhere: floats can tell it so
    table = correction.residuals_for(model, samples)
    scoring = samples[samples.scoring].iloc[:150].reset_index(drop=True)
    method = correction.OptimalInterpolation(length_km=200, days=10)
    result = design.data_denial(model, method, table, scoring, fractions=(0, 1), regions=(), log=quiet)
    with_floats, without = result["rmse 50-200 m"]
    assert with_floats < without and result.floats.tolist()[1] == 0
    design.write_report(result, "validation")


def test_checks(world, cubes, tmp_path):
    get = truth(world)
    samples = floats.argo_samples("validation").iloc[:200].reset_index(drop=True)
    table = check.against_argo(get, samples).set_index("product")
    assert abs(table.loc["ohc300", "bias"]) < 0.02 and table.loc["d20", "correlation"] > 0.9

    folder = tmp_path / check.VALUE_ADDED
    folder.mkdir()
    months = np.arange("2021-01", "2021-04", dtype="datetime64[M]")
    lats, lons = np.array([10.5, 11.5, 12.5]), np.array([60.5, 61.5, 62.5])
    with netCDF4.Dataset(folder / "2021.nc", "w") as ds:
        for name, size in (("time", 3), ("latitude", 3), ("longitude", 3)):
            ds.createDimension(name, size)
        ds.createVariable("time", "f8", ("time",)).units = "days since 1970-01-01"
        ds["time"][:] = (months.astype("datetime64[D]") + 10).astype(int)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lats
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lons
        rng = np.random.default_rng(0)
        for name, value in (("MLD", 30), ("ILD", 30), ("D26", 40), ("D20", 110), ("HTCNT", 260)):
            values = value + rng.normal(0, 3, (3, 3, 3))
            ds.createVariable(name, "f4", ("time", "latitude", "longitude"), fill_value=-1e34)[:] = values
    found = check.against_incois(get, months, folder=tmp_path, every=10)
    assert set(found["product"]) == {"d20", "d26", "ohc300", "ild"} and (found.n > 0).all()
    check.write_report({"test": found})


def test_download(world, cubes, tmp_path):
    get = truth(world)
    days = np.arange("2021-03-01", "2021-03-04", dtype="datetime64[D]")
    ds = download.cube(get, days, "temperature", "glorys", depths=[0, 100], box=(10.5, 11.5, 60.5, 61.5))
    assert dict(ds.sizes) == {"time": 3, "depth": 2, "lat": 4, "lon": 4}
    path = tmp_path / "cut.nc"
    path.write_bytes(download.to_netcdf(ds))
    with netCDF4.Dataset(path) as stored:
        assert stored.Conventions == "CF-1.8" and stored["depth"].positive == "down"
        assert stored["temperature"].standard_name == "sea_water_potential_temperature"
    text = download.to_csv(ds)
    assert text.startswith(f"# {NOTICE}")
    assert len(pd.read_csv(io.StringIO(text), comment="#")) == 3 * 2 * 16


def test_regional_report(world, cubes, tmp_path):
    tracks = storm()
    path = reports.regional("north_indian", "2021-05-01", "2021-07-31", truth(world), normal, tmp_path,
                            tracks=tracks, heatwave_share=lambda day, mask: 0.3)
    text = path.read_text(encoding="utf-8")
    assert NOTICE in text and "TEST" in text and "Heat content, 0-300 m" in text and "marine heatwave" in text
    assert (tmp_path / "series.png").exists() and (tmp_path / "profile.png").exists()
