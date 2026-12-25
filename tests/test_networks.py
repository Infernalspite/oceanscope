"""The gridded networks: shapes, the loss, and that a short training run learns the synthetic ocean."""

import numpy as np
import torch

from aquadepth import baselines, train
from aquadepth.nets import CNN
from modelmatch import compare

SETTINGS = {"width": 16, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 4,
            "steps_per_epoch": 40, "lr": 0.004, "gradient_weight": 0.3, "lags": [0]}


def test_cnn_keeps_the_grid_size():
    network = CNN(9, width=8, blocks=2)
    out = network(torch.zeros(2, 9, 13, 18))
    assert out.shape == (2, 15, 13, 18)
    assert CNN(9, width=8, blocks=2, outputs=3)(torch.zeros(1, 9, 12, 16)).shape == (1, 15, 3, 12, 16)


def test_loss_ignores_missing_targets_and_sees_gradient_errors():
    target = torch.zeros(1, 15, 4, 4)
    target[:, :, 0] = float("nan")
    predicted = torch.zeros(1, 15, 4, 4)
    predicted[:, :, 0] = 100.0
    weights, scale = torch.ones(1, 4), torch.ones(15)
    assert float(train.profile_loss(predicted, target, weights, scale, 0.3)) == 0.0
    constant = torch.ones(1, 15, 4, 4)
    zigzag = constant * torch.tensor([1.0, -1.0] * 7 + [1.0])[None, :, None, None]
    plain = [float(train.profile_loss(p, target, weights, scale, 0.0)) for p in (constant, zigzag)]
    with_steps = [float(train.profile_loss(p, target, weights, scale, 1.0)) for p in (constant, zigzag)]
    assert np.isclose(plain[0], plain[1])
    assert with_steps[1] > with_steps[0]


def test_patches_hold_enough_sea(world, cubes):
    patches = train.Patches(cubes.train, cubes.train.days(), 8, seed=0)
    x, y, rows, taken = patches.batch(3)
    assert len(taken) == 3
    assert x.shape == (3, cubes.train.size, 8, 8) and y.shape == (3, 15, 8, 8)
    assert rows.shape == (3, 8)
    assert torch.isfinite(y[:, 0]).float().mean() >= 0.2


def test_short_training_beats_climatology_and_survives_reload(world, cubes):
    model = train.GridModel(seed=0, variant="tiny", **SETTINGS)
    model.fit(cubes.train, cubes.train.days(), (cubes.validation, cubes.validation.days()), log=lambda *_: None)
    assert len(model.history) == SETTINGS["epochs"]
    tables, _ = compare.run({"climatology": (baselines.Climatology(), cubes.validation),
                                   "tiny": (model, cubes.validation)})
    assert compare.value(tables, "tiny") < 0.8 * compare.value(tables, "climatology")
    again = train.GridModel.load(model.path())
    day = cubes.validation.days()[30]
    assert np.allclose(again.anomaly(cubes.validation, day), model.anomaly(cubes.validation, day),
                       equal_nan=True, atol=1e-3)
