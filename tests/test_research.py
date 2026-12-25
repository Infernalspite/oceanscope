"""Hybrid encoder, masked pretraining, physics terms, fine-tuning and the experiment record."""

import numpy as np
import pandas as pd
import torch

from aquadepth import data, finetune, hybrid, physics, pretrain, registry, train
from modelmatch import experiments
from modelmatch.splits import load_splits

VIT = {"width": 16, "dim": 32, "depth": 1, "heads": 4, "token": 1, "latent": 8, "lags": [0], "conditioning": True,
       "patch": 12, "batch": 4, "accumulate": 1, "epochs": 2, "steps_per_epoch": 15, "lr": 0.003,
       "gradient_weight": 0.3}


def test_hybrid_shapes_embedding_and_attention():
    network = hybrid.Hybrid(13, VIT, context_start=6)
    x = torch.zeros(2, 13, 12, 16)
    assert network(x).shape == (2, 15, 12, 16)
    _, latent = network.encoder(x)
    assert latent.shape == (2, 8, 3, 4)
    block = network.encoder.blocks[0].attention
    block.keep_weights = True
    network(x)
    assert block.weights.shape == (2, 4, 12, 12)
    assert torch.allclose(block.weights.sum(dim=-1), torch.ones(2, 4, 12))


def test_hidden_blocks_look_like_gaps():
    x = torch.ones(2, 9, 16, 16)
    changed, hidden = pretrain.hide_blocks(x, channels=3, lags=1, ratio=0.5, block=4,
                                           generator=torch.Generator().manual_seed(0))
    assert 0 < hidden.float().mean() < 1
    where = hidden.expand(-1, 6, -1, -1)
    assert (changed[:, :6][where] == 0).all() and (changed[:, :6][~where] == 1).all()
    assert (changed[:, 6:] == 1).all()  # context maps are never hidden


def test_pretraining_never_sees_later_years(world, cubes):
    every = data.Cubes([2010, 2011, 2021])
    days = pretrain.pretrain_days(every)
    assert days.max() <= np.datetime64(load_splits()["train"][1])
    assert days.min() >= np.datetime64("2010-01-01")


def test_physics_terms_penalise_impossible_water(world, cubes):
    extra = physics.Physics(cubes.train, train.depth_scale(cubes.train))
    day = cubes.train.days()[0]
    patch = (day, (0, 0, 12, 16))
    x = torch.from_numpy(cubes.train.inputs(day))[None]
    y = torch.from_numpy(cubes.train.target(day).copy())[None]
    good = torch.nan_to_num(y) / torch.from_numpy(train.depth_scale(cubes.train))[None, :, None, None]
    bad = good + 40
    assert float(extra(bad, x, y, [patch])) > float(extra(good, x, y, [patch])) + 1


def test_pretrained_hybrid_trains_finetunes_and_is_recorded(world, cubes, monkeypatch, tmp_path):
    monkeypatch.setattr(experiments, "RESULTS", tmp_path / "experiments.csv")
    monkeypatch.setattr(experiments.tracking, "log_run", lambda *a, **k: None)
    settings = {**data.config(), "vit": VIT,
                "pretrain": {"mask_ratio": 0.5, "block": 4, "epochs": 1, "steps_per_epoch": 5, "batch": 4,
                             "lr": 0.001}}
    monkeypatch.setattr(data, "config", lambda: settings)
    row = experiments.train_variant("experiment1", "vit_pretrained", "vit", 0, pretrained=True, overrides=VIT,
                                    log=lambda *_: None)
    assert row["profiles"] > 100 and np.isfinite(row["rmse_all"])
    name, best = experiments.best()
    assert name == "vit_pretrained"
    model = registry.load("vit", best.file)
    day = cubes.validation.days()[7]
    assert model.embedding(model.cubes([2021]), day).shape == (8, 3, 4)

    # training floats: none of the synthetic profiles are in the training years, so make some
    floats = world.profiles.assign(time=world.profiles.time - pd.DateOffset(years=11))
    floats = floats[~floats.scoring]
    floats = floats.assign(i=((floats.lat - 10.125) / 0.25).round().astype(int),
                           j=((floats.lon - 60.125) / 0.25).round().astype(int))
    floats = floats.assign(day=floats.time.to_numpy().astype("datetime64[D]"),
                           year=floats.time.dt.year).reset_index(drop=True)
    tuned = finetune.finetune(model, floats, epochs=1, log=lambda *_: None)
    assert tuned.variant == "vit_pretrained_argo" and tuned.path().exists()
    experiments.freeze()
    assert registry.default_model() is not None
    experiments.write_report()
    assert "vit_pretrained" in (tmp_path / "experiments.md").read_text(encoding="utf-8")
