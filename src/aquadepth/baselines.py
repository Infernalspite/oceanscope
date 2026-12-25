"""Simple models the deep ones have to beat: climatology, ridge, LightGBM and a per-pixel network.

All of them see one cell at a time: the inputs of that cell and the season, indices and position.
Each predicts the temperature anomaly at the 15 depths.
"""

from pathlib import Path

import numpy as np

from aquadepth import data
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceandata.runner import DATA

MODELS = DATA / "models"


def sea_cells() -> tuple[np.ndarray, np.ndarray]:
    return np.nonzero(seafloor_mask()[0])


def day_features(cubes: data.Cubes, day) -> np.ndarray:
    """(sea cells, features) for one day."""
    i, j = sea_cells()
    return cubes.inputs(day)[:, i, j].T


def sample_rows(cubes: data.Cubes, days: np.ndarray, count: int, seed: int = 0):
    """A random sample of (features, anomaly) rows spread evenly over the days."""
    i, j = sea_cells()
    rng = np.random.default_rng(seed)
    per_day = max(min(int(np.ceil(count / len(days))), i.size), 1)
    features, targets = [], []
    for day in days:
        chosen = rng.choice(i.size, per_day, replace=False)
        features.append(cubes.inputs(day)[:, i[chosen], j[chosen]].T)
        targets.append(cubes.target(day)[:, i[chosen], j[chosen]].T)
    return np.concatenate(features), np.concatenate(targets)


class Model:
    """Common face of every model: fit on training days, predict a whole field for one day."""

    name = "model"

    def anomaly(self, cubes: data.Cubes, day) -> np.ndarray:
        i, j = sea_cells()
        domain = load_domain()
        field = np.full((len(domain.depths_m), domain.lat.size, domain.lon.size), np.nan, "float32")
        field[:, i, j] = self.predict_rows(day_features(cubes, day)).T
        field[~seafloor_mask()] = np.nan
        return field

    def predictor(self, cubes: data.Cubes):
        """`day -> temperature field`, for ModelMatch."""
        available = set(cubes.days(require_target=False).tolist())

        def predict(day):
            if np.datetime64(day, "D").item() not in available:
                return None
            return cubes.climatology([day])[0] + self.anomaly(cubes, day)

        return predict

    def predict_rows(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def path(cls) -> Path:
        return MODELS / f"{cls.name}.joblib"

    def save(self, path: Path | None = None) -> None:
        import joblib

        path = path or self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | None = None):
        import joblib

        return joblib.load(path or cls.path())


class Climatology(Model):
    """The training-years annual cycle: an anomaly of zero everywhere."""

    name = "climatology"

    def fit(self, cubes, days):
        return self

    def anomaly(self, cubes, day):
        field = np.zeros((len(load_domain().depths_m), *seafloor_mask().shape[1:]), "float32")
        field[~seafloor_mask()] = np.nan
        return field


class Ridge(Model):
    """Linear regression with a penalty, one set of weights per depth.

    The normal equations are accumulated day by day, so every training cell and day is used.
    """

    name = "ridge"

    def __init__(self, alpha: float | None = None):
        self.alpha = data.config()["ridge"]["alpha"] if alpha is None else alpha
        self.weights = None

    def fit(self, cubes, days):
        i, j = sea_cells()
        depths = len(load_domain().depths_m)
        k = cubes.size + 1
        xtx = np.zeros((depths, k, k))
        xty = np.zeros((depths, k))
        water = seafloor_mask()[:, i, j]
        for day in days:
            x = np.concatenate([day_features(cubes, day), np.ones((i.size, 1), "float32")], axis=1)
            y = cubes.target(day)[:, i, j]
            total = x.T @ x
            for depth in range(depths):
                valid = water[depth] & np.isfinite(y[depth])
                # deeper levels lack only a few cells, so subtracting them is cheaper
                missing = x[~valid]
                part = total - missing.T @ missing
                xtx[depth] += part
                xty[depth] += x[valid].T @ y[depth, valid]
        penalty = np.eye(k) * self.alpha
        penalty[-1, -1] = 0.0  # the intercept is not penalised
        self.weights = np.stack([np.linalg.solve(xtx[d] + penalty, xty[d]) for d in range(depths)])
        return self

    def predict_rows(self, features):
        x = np.concatenate([features, np.ones((len(features), 1), "float32")], axis=1)
        return (x @ self.weights.T).astype("float32")


class LightGBM(Model):
    """Gradient-boosted trees, one booster per depth, on a large random sample."""

    name = "lightgbm"

    def __init__(self, **overrides):
        self.settings = data.config()["lightgbm"] | overrides
        self.boosters = []

    def fit(self, cubes, days):
        import lightgbm as lgb

        x, y = sample_rows(cubes, days, self.settings["samples"])
        self.boosters = []
        parameters = {"objective": "regression", "num_leaves": self.settings["leaves"], "verbosity": -1,
                      "learning_rate": self.settings["learning_rate"], "feature_fraction": 0.8,
                      "bagging_fraction": 0.8, "bagging_freq": 1, "min_data_in_leaf": 200, "seed": 0}
        for depth in range(y.shape[1]):
            valid = np.isfinite(y[:, depth])
            train = lgb.Dataset(x[valid], label=y[valid, depth], free_raw_data=True)
            self.boosters.append(lgb.train(parameters, train, num_boost_round=self.settings["rounds"]))
        return self

    def predict_rows(self, features):
        return np.stack([b.predict(features) for b in self.boosters], axis=1).astype("float32")


class PixelNetwork(Model):
    """A small fully connected network applied to each cell on its own."""

    name = "pixel_mlp"

    def __init__(self, seed: int = 0, **overrides):
        self.settings = data.config()["pixel_mlp"] | overrides
        self.seed = seed
        self.state, self.features, self.scale = None, None, None
        self._network = None

    def _build(self):
        import torch

        layers, width = [], self.features
        for hidden in self.settings["hidden"]:
            layers += [torch.nn.Linear(width, hidden), torch.nn.GELU(), torch.nn.Dropout(self.settings["dropout"])]
            width = hidden
        return torch.nn.Sequential(*layers, torch.nn.Linear(width, len(load_domain().depths_m)))

    def fit(self, cubes, days):
        import torch

        torch.manual_seed(self.seed)
        x, y = sample_rows(cubes, days, self.settings["samples"], seed=self.seed)
        self.features = x.shape[1]
        self.scale = np.maximum(cubes.stats["target_std"], 0.05).astype("float32")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        network = self._build().to(device)
        optimiser = torch.optim.AdamW(network.parameters(), lr=self.settings["lr"], weight_decay=0.01)
        steps = self.settings["epochs"] * (len(x) // self.settings["batch"] + 1)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, self.settings["lr"], total_steps=steps)
        x_all = torch.from_numpy(np.ascontiguousarray(x, "float32"))
        y_all = torch.from_numpy((y / self.scale).astype("float32"))
        order = torch.Generator().manual_seed(self.seed)
        for _ in range(self.settings["epochs"]):
            for batch in torch.randperm(len(x_all), generator=order).split(self.settings["batch"]):
                xb, yb = x_all[batch].to(device), y_all[batch].to(device)
                valid = torch.isfinite(yb)
                error = torch.where(valid, network(xb) - torch.nan_to_num(yb), torch.zeros_like(yb))
                loss = (error**2).sum() / valid.sum()
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                schedule.step()
        self.state = {k: v.cpu() for k, v in network.state_dict().items()}
        self._network = None
        return self

    def predict_rows(self, features):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._network is None:
            self._network = self._build()
            self._network.load_state_dict(self.state)
            self._network.to(device).eval()
        with torch.no_grad():
            out = self._network(torch.from_numpy(np.ascontiguousarray(features, "float32")).to(device))
        return (out.cpu().numpy() * self.scale).astype("float32")

    def __getstate__(self):
        return {k: (None if k == "_network" else v) for k, v in self.__dict__.items()}


BASELINES = {model.name: model for model in (Climatology, Ridge, LightGBM, PixelNetwork)}
