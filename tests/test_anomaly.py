"""An event put into the synthetic ocean must be found, and normal water left alone."""

import netCDF4
import numpy as np

from conftest import small_domain
from modelmatch import evaluate as floats
from oceananomaly import analysis, baseline, evaluate, gating, heatwaves, series
from oceananomaly.detectors import all_detectors
from oceandata import incois
from oceandata.domain import load_domain
from oceantime import derived

quiet = lambda *_: None
BLOCK_DAYS = (np.datetime64("2021-04-01"), np.datetime64("2021-04-16"))
ROWS, COLUMNS, LEVELS = slice(3, 8), slice(4, 10), slice(3, 10)  # 20 to 150 m
EXTRA = 5.0


def with_event(days):
    """The reanalysis with a warm block put into April 2021."""
    days = np.asarray(days, "datetime64[D]")
    anomaly = series.reanalysis(days)
    inside = (days >= BLOCK_DAYS[0]) & (days < BLOCK_DAYS[1])
    for k in np.flatnonzero(inside):
        anomaly[k, LEVELS, ROWS, COLUMNS] += EXTRA
    return anomaly


def training_series(year):
    from aquadepth import data

    return data.year_days(year), baseline.reanalysis_year(year)


def test_heatwave_rules():
    exceed = np.zeros((40, 1), bool)
    for first, last in ((2, 6), (10, 16), (18, 23), (27, 33)):
        exceed[first:last] = True
    found = heatwaves.events(exceed)[:, 0]
    assert not found[2:6].any()  # four days are too short
    assert found[10:23].all()  # two events two days apart are one
    assert not found[23:27].any() and found[27:33].all()  # four days apart they are two
    days = np.arange("2021-01-01", "2021-02-10", dtype="datetime64[D]")
    listed = heatwaves.describe(days, np.where(exceed[:, 0], 2.5, 0.0), np.zeros(40), np.ones(40))
    assert [e["days"] for e in listed] == [13, 6] and listed[0]["category"] == "strong"


def test_derived_quantities():
    depths = np.asarray(load_domain().depths_m, "float64")
    column = 30 - 0.1 * np.minimum(depths, 200) - 0.01 * np.maximum(depths - 200, 0)
    temperature = column[:, None, None].copy()
    assert abs(derived.isotherm_depth(temperature, 20.0)[0, 0] - 100) < 1e-6
    assert abs(derived.isotherm_depth(temperature, 26.0)[0, 0] - 40) < 1e-6
    # 80 degree-metres above 26 degrees
    assert abs(derived.cyclone_heat_potential(temperature)[0, 0] - 80 * 1025 * 3993 / 1e7) < 0.01
    assert derived.cyclone_heat_potential(temperature - 5)[0, 0] == 0
    assert abs(derived.isothermal_layer_depth(temperature)[0, 0] - 12) < 1e-6
    shallow = temperature.copy()
    shallow[depths > 200] = np.nan
    assert np.isnan(derived.heat_content(shallow)[0, 0]) and derived.heat_content(temperature)[0, 0] > 0
    mixed = derived.mixed_layer_depth(temperature, np.full(temperature.shape, 35.0), np.array([15.0]),
                                      np.array([65.0]))
    assert 10 < mixed[0, 0] < 14


def test_detectors_find_the_event(world, cubes, tmp_path):
    normal = baseline.build([2010, 2011], tmp_path, log=quiet)
    detectors = all_detectors(forest={"samples": 5000, "trees": 50},
                              autoencoder={"steps": 200, "patch": 8, "batch": 4})
    for detector in detectors.values():
        detector.fit(normal, [2010, 2011], training_series, log=quiet)
        detector.save(tmp_path)

    days = np.arange("2021-03-01", "2021-05-20", dtype="datetime64[D]")
    anomaly = with_event(days)
    there = int((np.datetime64("2021-04-09") - days[0]).astype(int))
    for name, detector in detectors.items():
        score = detector.scores(anomaly, days, normal)[there]
        inside, outside = score[ROWS, COLUMNS], score[9:, 11:]
        assert np.nanmean(inside) > np.nanmean(outside), name
        assert (inside >= 1).mean() > (outside >= 1).mean(), name
        assert np.isnan(score[0]).all()  # the coast
        again = all_detectors()[name].load(tmp_path)
        np.testing.assert_allclose(again.scores(anomaly, days, normal)[there], score, rtol=1e-4)

    analysis.choose("heatwave", tmp_path)
    found = analysis.Analysis(tmp_path).day("2021-04-09", with_event, cubes=cubes.validation)
    assert (found["status"][ROWS, COLUMNS] == gating.EVENT).mean() > 0.9
    assert found["heatwave"][6, ROWS, COLUMNS].max() >= 1
    assert found["warming"]["flag"][ROWS, COLUMNS].all()
    assert (found["records"][6, ROWS, COLUMNS] == 1).mean() > 0.9
    assert not found["uncertainty_checked"]

    # a wide interval or an unobserved surface must stop the flag
    flag = found["score"] >= 1
    wide = gating.gate(flag, found["anomaly"], np.ones(flag.shape), np.full(found["anomaly"].shape, 50.0))
    blind = gating.gate(flag, found["anomaly"], np.zeros(flag.shape))
    assert set(np.unique(wide[flag])) == {gating.UNCERTAIN}
    assert set(np.unique(blind[flag])) == {gating.UNOBSERVED}

    check_floats(detectors, normal)
    check_incois(detectors, normal, tmp_path)


def check_floats(detectors, normal):
    """Floats that saw the event are where the detectors flag."""
    samples = floats.argo_samples("validation").reset_index(drop=True)
    samples["day"] = samples.day.to_numpy().astype("datetime64[D]")
    seen = (samples.day >= BLOCK_DAYS[0]) & (samples.day < BLOCK_DAYS[1])
    seen &= samples.i.between(ROWS.start, ROWS.stop - 1) & samples.j.between(COLUMNS.start, COLUMNS.stop - 1)
    for z in load_domain().depths_m[LEVELS]:
        samples.loc[seen, f"t{z}"] += EXTRA
    table = evaluate.compare(detectors, with_event, normal, samples, log=quiet)
    assert set(table.detector) == set(detectors) and set(table.events_of) == {"any", "warm"}
    best = table[(table.events_of == "warm")].set_index("detector")
    assert best.loc["zscore", "events"] > 0 and best.loc["zscore", "auc"] > 0.7


def check_incois(detectors, normal, folder):
    """A monthly grid on a 1 degree mesh with the same warm month."""
    domain = small_domain()
    target = folder / "incois_argo_mnt_VAM"
    target.mkdir()
    months = np.arange("2010-01", "2022-01", dtype="datetime64[M]")
    lats, lons = np.array([10.5, 11.5, 12.5]), np.array([60.5, 61.5, 62.5, 63.5])
    depths = np.array([0.0, 50, 100, 200, 500])
    rng = np.random.default_rng(0)
    values = 25 - depths[None, :, None, None] / 50 + rng.normal(0, 0.1, (len(months), 5, 3, 4))
    values[months == np.datetime64("2021-04"), 1:4, 1:, 1:3] += 3
    with netCDF4.Dataset(target / "all.nc", "w") as ds:
        for name, size in (("time", len(months)), ("ZAX", 5), ("latitude", 3), ("longitude", 4)):
            ds.createDimension(name, size)
        ds.createVariable("time", "f8", ("time",)).units = "days since 1970-01-01"
        ds["time"][:] = (months.astype("datetime64[D]") + 14).astype(int)
        for name, points in (("ZAX", depths), ("latitude", lats), ("longitude", lons)):
            ds.createVariable(name, "f8", (name,))[:] = points
        ds.createVariable("TEMP", "f4", ("time", "ZAX", "latitude", "longitude"), fill_value=-999.0)[:] = values
    name, grid = incois.temperature(folder)
    assert name == "incois_argo_mnt_VAM" and grid["temperature"].shape == (len(months), 5, 3, 4)
    days = np.arange("2021-01-01", "2021-07-01", dtype="datetime64[D]")
    table = evaluate.compare_incois(detectors, with_event, normal, grid, days, log=quiet)
    assert len(table) == len(detectors) and (table.events > 0).all()
    assert table.set_index("detector").loc["zscore", "auc"] > 0.6
    assert domain.lat[0] < lats[0] + 1
