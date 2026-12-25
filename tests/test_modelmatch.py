"""Metrics, the training cubes, the baselines and the leakage rules, on the synthetic ocean."""

import numpy as np

from aquadepth import baselines, data
from modelmatch import compare, evaluate, metrics, report
from modelmatch.splits import load_splits


def test_metrics_of_a_known_error():
    accumulator = metrics.Accumulator()
    observed = np.random.default_rng(0).normal(20, 2, (500, 15))
    climatology = np.full_like(observed, 20.0)
    accumulator.add("all", observed + 1.0, observed, climatology)
    row = accumulator.table().set_index("depth").loc["100 m"]
    assert np.isclose(row.rmse, 1.0) and np.isclose(row.bias, 1.0) and np.isclose(row.mae, 1.0)
    assert np.isclose(row.correlation, 1.0) and np.isclose(row.anomaly_correlation, 1.0)
    assert np.isclose(row.skill, 1 - 1 / np.mean((observed[:, 7] - 20) ** 2), atol=1e-6)


def test_no_reanalysis_or_in_situ_product_is_an_input():
    """Leakage rule: nothing built from GLORYS or from float profiles may be fed to a model."""
    from pathlib import Path

    import yaml

    config = yaml.safe_load((Path(data.ROOT) / "configs" / "model.yaml").read_text(encoding="utf-8"))
    for name, channel in config["channels"].items():
        for source, _ in channel["sources"]:
            assert not source.startswith(("glorys", "armor", "bgc", "sss_multiobs", "argo", "incois")), name


def test_statistics_ignore_validation_years(world):
    before = data.statistics()["target_cycle"].copy()
    fingerprint = data.statistics()["meta"]["fingerprint"]
    original = world.fields[2021]["thetao"]
    world.store("glorys_thetao", 2021, {"thetao": original + 5})
    try:
        assert data.statistics_current()
        data.fit_statistics()
        assert data.statistics()["meta"]["fingerprint"] == fingerprint
        assert np.allclose(data.statistics()["target_cycle"], before, equal_nan=True)
    finally:
        world.store("glorys_thetao", 2021, {"thetao": original})
    assert set(data.statistics()["meta"]["years"]["target"]) == {2010, 2011}


def test_splits_stay_apart():
    splits = load_splits()
    assert splits["train"][1] < splits["validation"][0] < splits["test"][0]


def test_cubes_hold_masks_and_context(cubes):
    day = cubes.train.days()[10]
    values = cubes.train.inputs(day)
    assert values.shape == (cubes.train.size, 12, 16)
    assert values.shape[0] == 2 * 3 + 7
    # three values, then their three masks, then the context maps
    assert values[3].max() == 1 and values[3][0].max() == 0  # the sst mask is off on land
    assert not values[2].any() and not values[5].any()  # no wind store: zeros and mask off
    target = cubes.train.target(day)
    assert np.isnan(target[:, 0]).all() and np.isfinite(target[:, 2:]).all()
    assert cubes.train.describe()["unavailable"] == ["wind_u"]


def test_lags_reach_into_the_year_before(world):
    stacked = data.Cubes([2011], lags=(0, 7))
    assert stacked.size == 2 * 3 * 2 + 7
    early = stacked.inputs(np.datetime64("2011-01-03"))
    assert early[6 + 3].max() == 1  # the sst mask of the day one week before, in 2010


def test_ridge_beats_climatology_and_report_is_written(world, cubes, tmp_path):
    days = cubes.train.days()  # the synthetic 2010 and 2011 are training years
    ridge = baselines.Ridge(alpha=1.0).fit(cubes.train, days)
    samples = evaluate.argo_samples("validation")
    assert len(samples) > 200 and samples.i.min() >= 1
    tables = {}
    for name, model in (("climatology", baselines.Climatology()), ("ridge", ridge)):
        accumulator, sampled = evaluate.evaluate(model.predictor(cubes.validation), samples)
        tables[name] = accumulator.table()
        assert len(sampled) == len(samples)

    def rmse(name, depth):
        table = tables[name]
        return float(table[(table.group == "all") & (table.depth == depth)].rmse.iloc[0])

    assert rmse("ridge", "50-200 m") < 0.6 * rmse("climatology", "50-200 m")
    path = report.write("trial", "Trial", tables, ["synthetic"], folder=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "RMSE" in text and "ridge" in text and (tmp_path / "trial.csv").exists()
    ridge.save()
    loaded = baselines.Ridge.load()
    assert np.allclose(loaded.weights, ridge.weights)


def test_tree_and_network_baselines_run(world, cubes):
    days = cubes.train.days()[::4]
    for model in (baselines.LightGBM(samples=4000, rounds=20),
                  baselines.PixelNetwork(samples=4000, epochs=2, batch=256, hidden=[32, 32])):
        model.fit(cubes.train, days)
        field = model.anomaly(cubes.validation, cubes.validation.days()[5])
        assert field.shape == (15, 12, 16)
        assert np.isfinite(field[:, 2:]).all() and np.isnan(field[:, 0]).all()


def test_scores_say_when_the_training_period_is_incomplete(cubes):
    days = cubes.train.split_days("train")
    record = data.training_record(cubes.train, days)
    assert record["days"] == len(days)
    assert any(line.startswith("**Preliminary:**") for line in data.training_notes(record))
    assert not any("Preliminary" in line for line in data.training_notes({**record, "days": 4018}))
    assert "fit it again" in data.training_notes(None)[0]


def test_a_model_fitted_with_other_input_scaling_is_not_scored(world, cubes):
    days = cubes.train.split_days("train")
    record = data.training_record(cubes.train, days)
    assert not data.statistics_changed(record) and not data.statistics_changed(None)
    ridge = baselines.Ridge(alpha=1.0).fit(cubes.train, days)
    for fitted_on, used in ((record, True), ({**record, "statistics": "older"}, False)):
        ridge.fitted_on = fitted_on
        ridge.save()
        assert ("ridge" in compare.saved_baselines(cubes.validation)) is used
    ridge.path().unlink()
