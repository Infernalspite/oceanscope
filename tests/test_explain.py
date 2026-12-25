"""The explanations must find the input that drives the synthetic ocean, and add up."""

import numpy as np

from api import explanations
from aquadepth import correction, data, hybrid, train
from explain import attention, attribution, consistency, embedding

CNN = {"width": 16, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 4, "steps_per_epoch": 40,
       "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}


def test_attributions_add_up_and_point_at_the_driver(world, cubes, tmp_path, monkeypatch):
    model = train.GridModel(seed=0, variant="explain", **CNN)
    model.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    day = cubes.validation.days()[100]
    # depth index 0 is the surface, which in the synthetic ocean follows the surface temperature
    point = attribution.Point(model, cubes.validation, day, 6, 8, 0)
    found = attribution.explain(point)
    reference = float(point.output(point.reference()[None]).detach()[0])
    for method in ("shap", "integrated_gradients"):
        assert abs(sum(found[method].values()) - (found["anomaly"] - reference)) < 0.15
        assert found[method]["wind_u"] == 0 or abs(found[method]["wind_u"]) < 0.05
        assert max(found[method], key=lambda n: abs(found[method][n])) == "sst"
    assert found["map"].shape == (12, 16)

    monkeypatch.setattr(consistency.report, "REPORTS", tmp_path)
    served = explanations.point(model, day, 6, 8, 0)
    assert abs(served["anomaly"] - model.anomaly(cubes.validation, day)[0, 6, 8]) < 0.02
    assert explanations.looked_at(model, day, 6, 8) == {"basin": None, "floats": []}

    table = consistency.run([model], days=1, places=(("middle", 11.5, 62.0),), depths=(0, 100),
                            log=lambda *_: None)
    assert len(table) == 2
    consistency.write_report(table)
    assert (tmp_path / "explanations.md").exists()


def test_attention_and_embedding(world, cubes, tmp_path):
    settings = {"width": 16, "dim": 32, "depth": 2, "heads": 4, "token": 1, "latent": 8, "lags": [0],
                "conditioning": True, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1,
                "steps_per_epoch": 5, "lr": 0.002, "gradient_weight": 0.0}
    model = hybrid.HybridModel(seed=0, variant="attend", **settings)
    model.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    day = cubes.validation.days()[10]
    shares = attention.basin_attention(model, cubes.validation, day, 6, 8)
    assert shares.shape == (12, 16) and shares.min() >= 0

    found = embedding.explore(model, cubes.validation, cubes.validation.days()[::5], tmp_path / "e.png")
    assert 0 <= found["season"] <= 1 and (tmp_path / "e.png").exists()
    assert len(found["table"]) == len(cubes.validation.days()[::5])


def test_float_attention_weights_sum_to_one():
    from test_correction import smooth_residuals

    obs = smooth_residuals()
    settings = {"hidden": 16, "heads": 4, "layers": 2, "neighbours": 5, "radius_km": 400, "window_days": 10,
                "epochs": 1, "lr": 0.01}
    method = correction.GraphCorrection(settings).fit(obs, log=lambda *_: None)
    context = correction.context_for(obs, 18_040, 10)
    rows = attention.float_attention(method, obs, context, 11.5, 62.0, 18_040, np.zeros(15, "float32"))
    assert rows and abs(sum(r["weight"] for r in rows) - 1) < 1e-4
    assert rows[0]["weight"] >= rows[-1]["weight"]


def test_rank_agreement():
    a = {"x": 3.0, "y": -2.0, "z": 0.1}
    assert consistency.rank_agreement(a, {"x": 1.0, "y": 0.5, "z": 0.01}) == 1.0
    assert consistency.rank_agreement(a, {"x": 0.01, "y": 0.5, "z": 1.0}) == -1.0
    assert consistency.verdict_of(0.9, 0.3).startswith("NOT")
    assert consistency.verdict_of(0.9, float("nan")).startswith("consistent between methods")
    assert consistency.verdict_of(float("nan"), 0.9).startswith("not assessable")
    assert data.config()["uncertainty"]["coverage"] == 0.9
