"""The float correction on made-up residuals that are smooth in space, so neighbours carry them."""

import numpy as np
import pytest

from aquadepth import correction
from modelmatch import experiment2


def smooth_residuals(floats: int = 30, days: int = 60, seed: int = 0) -> dict:
    """Floats drifting on the grid; the model's error is a slow function of position and time."""
    rng = np.random.default_rng(seed)
    lat0, lon0 = rng.uniform(10.3, 12.8, floats), rng.uniform(60.3, 63.8, floats)
    rows = [(f, d) for d in range(days) for f in range(floats) if (d + f) % 3 == 0]
    platform = np.array([str(f) for f, _ in rows])
    day = np.array([18_000 + d for _, d in rows])
    lat = np.array([lat0[f] for f, _ in rows])
    lon = np.array([lon0[f] for f, _ in rows])
    truth = np.sin(lat * 2.0) * np.cos(lon * 1.5) * (1 + 0.3 * np.sin(day / 15))
    residual = truth[:, None] * np.linspace(1.0, 0.4, 15)[None] + rng.normal(0, 0.03, (len(rows), 15))
    residual[::7, 12:] = np.nan
    return {"lat": lat, "lon": lon, "day": day, "platform": platform,
            "scoring": np.array([int(p) % 5 == 0 for p in platform]), "quality": np.ones(len(rows)),
            "residual": residual.astype("float32"), "predicted": np.zeros((len(rows), 15), "float32")}


def error(obs, targets, guess):
    return float(np.sqrt(np.nanmean((obs["residual"][targets] - guess) ** 2)))


def test_context_never_holds_scoring_floats():
    obs = smooth_residuals()
    chosen = correction.context_for(obs, 18_040, 10, exclude={"1"})
    assert len(chosen) and not obs["scoring"][chosen].any()
    assert "1" not in set(obs["platform"][chosen])
    assert (obs["day"][chosen] <= 18_040).all() and (obs["day"][chosen] > 18_030).all()


def test_interpolation_recovers_smooth_errors_and_fades_away():
    obs = smooth_residuals()
    targets = np.flatnonzero(obs["scoring"] & (obs["day"] == 18_045))
    context = correction.context_for(obs, 18_045, 20)
    method = correction.OptimalInterpolation(length_km=80, days=20, noise_ratio=0.1)
    guess = method.correct(obs, context, obs["lat"][targets], obs["lon"][targets], 18_045)
    assert error(obs, targets, guess) < 0.7 * error(obs, targets, 0.0)
    far = method.correct(obs, context, [28.0], [100.0], 18_045)
    assert np.allclose(far, 0)


def test_graph_network_learns_the_correction():
    pytest.importorskip("torch_geometric")
    obs = smooth_residuals()
    settings = {"hidden": 32, "heads": 4, "layers": 2, "neighbours": 8, "radius_km": 200, "window_days": 10,
                "epochs": 12, "lr": 0.01}
    method = correction.GraphCorrection(settings).fit(obs, log=lambda *_: None)
    targets = np.flatnonzero(obs["scoring"] & (obs["day"] > 18_030))
    total, base = 0.0, 0.0
    for day in np.unique(obs["day"][targets]):
        here = targets[obs["day"][targets] == day]
        context = correction.context_for(obs, int(day), 10)
        guess = method.correct(obs, context, obs["lat"][here], obs["lon"][here], int(day), obs["predicted"][here])
        total += np.nansum((obs["residual"][here] - guess) ** 2)
        base += np.nansum(obs["residual"][here] ** 2)
    assert total < 0.75 * base


def test_graph_of_a_large_field_stays_small_and_distance_bins_are_labelled():
    obs = smooth_residuals()
    context = correction.context_for(obs, 18_040, 10)
    lat, lon = np.full(3000, 11.0), np.linspace(60.2, 63.8, 3000)
    nodes, edges, features, fade = correction.build_graph(
        obs, context, lat, lon, np.zeros((3000, 15), "float32"), 18_040,
        {"window_days": 10, "radius_km": 400, "neighbours": 6}, np.ones(15, "float32"))
    assert len(nodes) == len(context) + 3000 and fade.shape == (3000, 2)
    assert edges.shape[1] <= 6 * len(nodes) and features.shape == (edges.shape[1], 5)
    labels = experiment2.distance_labels(obs, context, np.arange(5))
    assert all(label[0] in "abcd" for label in labels)
    assert experiment2.distance_labels(obs, context[:0], np.arange(2))[0].startswith("e")


def test_experiment_2_runs_from_model_to_report(world, monkeypatch, tmp_path):
    from aquadepth import data, train

    config = {**data.config(),
              "gnn": {"hidden": 16, "heads": 4, "layers": 1, "neighbours": 6, "radius_km": 200,
                      "window_days": 10, "epochs": 1, "lr": 0.01}}
    monkeypatch.setattr(data, "config", lambda: config)
    monkeypatch.setattr(correction, "RESIDUALS", tmp_path)
    monkeypatch.setattr(experiment2.tracking, "log_run", lambda *a, **k: None)
    settings = {"width": 16, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 2,
                "steps_per_epoch": 15, "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}
    model = train.GridModel(seed=0, variant="e2", **settings)
    cubes = data.Cubes([2010, 2011])
    model.fit(cubes, cubes.days(), log=lambda *_: None)

    message = experiment2.run(model, folds=2, log=lambda *_: None)
    assert "best correction" in message
    assert (tmp_path / "e2_train.parquet").exists() and (tmp_path / "e2_validation.parquet").exists()
    method = correction.load_choice()
    day = np.datetime64("2021-06-01")
    table = correction.stored_residuals(model)
    adjusted = correction.corrected_field(model, method, table, day)
    assert adjusted.shape == (15, 12, 16) and np.isfinite(adjusted[:, 2:]).all()
