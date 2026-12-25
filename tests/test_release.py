"""Freezing a release, scoring it, and the rule that the sealed year is opened for one release only."""

import json

import pytest

from aquadepth import baselines, correction, predictions, registry, train, uncertainty
from modelmatch import evaluate, release, report

CNN = {"width": 8, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1, "steps_per_epoch": 20,
       "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}


def test_release(world, cubes, monkeypatch, tmp_path):
    models, reports = tmp_path / "models", tmp_path / "reports"
    monkeypatch.setattr(baselines, "MODELS", models)
    monkeypatch.setattr(report, "REPORTS", reports)
    monkeypatch.setattr(correction, "RESIDUALS", tmp_path / "residuals")
    with pytest.raises(release.ReleaseError, match="no default model"):
        release.freeze()

    model = train.GridModel(0, "released", **CNN)
    model.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    registry.set_default("cnn", model.path().name)
    baselines.Ridge().fit(cubes.train, cubes.train.days()).save()
    correction.save_choice(correction.OptimalInterpolation())
    # the synthetic ocean has floats for one year only, so it calibrates and scores on that year
    floats = evaluate.argo_samples("validation")
    calibration = uncertainty.calibrate(uncertainty.at_floats(uncertainty.Ensemble([model]), floats), "scaled", 0.9)
    uncertainty.save("ensemble", "scaled", calibration, [model.path().name], "cnn")
    with pytest.raises(release.ReleaseError, match="nothing is frozen"):
        release.verify()

    manifest = release.freeze()
    assert set(manifest["files"]) == {"default.json", "released_seed0.pt", "uncertainty.json", "correction.json",
                                      "ridge.joblib"}
    assert release.verify()["files"] == manifest["files"]
    summary = release.score("validation", log=lambda *_: None).read_text(encoding="utf-8")
    for expected in ("| aquadepth |", "| climatology |", "| ridge |", "| glorys |", "with float correction",
                     "(accepted range 85-95%: met)"):
        assert expected in summary, expected
    assert (reports / "final_validation.csv").exists() and (reports / "final_validation_coverage.csv").exists()

    assert release.open_sealed(manifest) == "final_sealed"
    assert release.open_sealed(manifest) == "final_sealed"  # the same release may be run again
    held = registry.default_model()  # as a running service would hold it
    before = predictions.stamp(held, 2021)
    model.network.heads.read.bias.data += 0.1
    model.save()
    # the service still holds the old weights, so what it works out must not be filed under the new ones
    assert predictions.stamp(held, 2021) == before != predictions.stamp(registry.default_model(), 2021)
    with pytest.raises(release.ReleaseError, match="released_seed0.pt"):
        release.verify()
    other = release.freeze()
    with pytest.raises(release.ReleaseError, match="another release"):
        release.open_sealed(other)
    assert release.open_sealed(other, reproducing=True) == "final_sealed_reproduction"
    openings = json.loads((reports / "sealed_opened.json").read_text(encoding="utf-8"))["openings"]
    assert [o["reproduction"] for o in openings] == [False, False, True]
