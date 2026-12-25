"""Calibration arithmetic, and the whole of Experiment 3 on the synthetic ocean."""

import numpy as np
import pandas as pd

from aquadepth import data, uncertainty
from modelmatch import experiment3


def made_up(spread: float, claimed: float, rows: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Errors with standard deviation `spread`, intervals that claim `claimed`."""
    rng = np.random.default_rng(seed)
    observed = rng.normal(0, spread, rows)
    half = uncertainty.Z90 * claimed
    return pd.DataFrame({"depth": rng.choice([10, 100], rows), "region": "arabian_sea", "centre": 0.0,
                         "low": -half, "high": half, "observed": observed, "scoring": False})


def test_calibration_repairs_overconfident_and_timid_intervals():
    for mode in ("scaled", "additive"):
        for claimed in (0.3, 3.0):
            table = made_up(1.0, claimed)
            calibration = uncertainty.calibrate(table, mode, 0.9)
            fresh = uncertainty.apply(made_up(1.0, claimed, seed=1), calibration, mode)
            assert abs(uncertainty.coverage_table(fresh).iloc[0].coverage - 0.9) < 0.02


def test_reliability_rises_with_predicted_width():
    rng = np.random.default_rng(2)
    spread = rng.uniform(0.1, 2.0, 5000)
    table = pd.DataFrame({"centre": 0.0, "observed": rng.normal(0, spread), "low": -spread, "high": spread})
    curve = uncertainty.reliability(table)
    assert len(curve) == 10 and curve.rmse.iloc[-1] > 4 * curve.rmse.iloc[0]


def test_experiment_3_end_to_end(world, monkeypatch, tmp_path):
    from aquadepth import registry

    config = {**data.config(),
              "cnn": {"width": 16, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 2,
                      "steps_per_epoch": 15, "lr": 0.004, "gradient_weight": 0.0, "lags": [0]},
              "uncertainty": {"members": 2, "dropout_passes": 8, "quantiles": [0.05, 0.5, 0.95],
                              "coverage": 0.9}}
    monkeypatch.setattr(data, "config", lambda: config)
    monkeypatch.setattr(experiment3.tracking, "log_run", lambda *a, **k: None)
    floats = world.profiles.assign(day=world.profiles.time.to_numpy().astype("datetime64[D]"))
    floats = floats.assign(year=floats.time.dt.year,
                           i=((floats.lat - 10.125) / 0.25).round().astype(int),
                           j=((floats.lon - 60.125) / 0.25).round().astype(int))
    floats = floats[floats.i >= 1]
    # the synthetic ocean has no 2022, so two halves of 2021 stand for calibration and check
    halves = {"calibration": floats[(floats.year == 2021) & (floats.day.dt.month <= 6)],
              "validation": floats[(floats.year == 2021) & (floats.day.dt.month > 6)]}
    monkeypatch.setattr(uncertainty, "float_samples", lambda split: halves[split].reset_index(drop=True))

    methods = experiment3.build_methods("cnn", "u", log=lambda *_: None)
    message = experiment3.run(methods, "cnn", log=lambda *_: None)
    assert "coverage" in message
    product = uncertainty.load()
    day = np.datetime64("2021-07-10")
    field = product.field(day)
    assert field["low"].shape == (15, 12, 16)
    sea = np.isfinite(field["centre"])
    assert (field["high"][sea] >= field["low"][sea]).all()
    assert registry.families()["cnn"](0, "u_quantiles", quantiles=[0.05, 0.5, 0.95]).path().exists()


def test_members_follow_the_recipe_of_the_model_in_use(world, cubes, monkeypatch):
    from aquadepth import baselines, finetune, registry, train

    recipe = {"width": 8, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1,
              "steps_per_epoch": 3, "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}
    config = {**data.config(), "cnn": {**recipe, "width": 32},
              "uncertainty": {"members": 2, "dropout_passes": 2, "quantiles": [0.05, 0.5, 0.95], "coverage": 0.9}}
    monkeypatch.setattr(data, "config", lambda: config)
    chosen = baselines.MODELS / "default.json"
    before = chosen.read_text(encoding="utf-8") if chosen.exists() else None
    floats = finetune.training_profiles()
    monkeypatch.setattr(finetune, "training_profiles", lambda: floats.iloc[:40])

    base = train.GridModel(0, "recipe", **recipe, physics=True)
    base.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    tuned = finetune.finetune(base, floats.iloc[:40], epochs=1, log=lambda *_: None)
    registry.set_default("cnn", tuned.path().name)
    try:
        methods = experiment3.build_methods("cnn", log=lambda *_: None)
        members = [*methods["ensemble"].members, methods["dropout"].model, methods["quantiles"].model]
        assert [m.variant for m in members] == ["recipe_argo", "recipe_argo", "recipe_dropout_argo",
                                                "recipe_quantiles_argo"]
        for found in members:  # the recipe of the model in use, not the plain settings of the family
            assert found.settings["width"] == 8 and found.settings["physics"] and found.settings["finetuned"]
        assert members[1].seed == 1 and members[2].settings["dropout"] == 0.1
        centre, low, high = methods["quantiles"].predict(methods["quantiles"].cubes([2021]),
                                                         np.datetime64("2021-07-10"))
        assert centre.shape == low.shape == high.shape == (15, 12, 16)
    finally:
        if before is None:
            chosen.unlink(missing_ok=True)
        else:
            chosen.write_text(before, encoding="utf-8")
