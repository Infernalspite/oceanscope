"""Four ways to decide that a cell is unusual. All take anomalies (day, depth, lat, lon).

Each returns one score per day and cell, scaled so that 1 is its flagging threshold, over the upper
200 m where events matter and are best constrained. Thresholds of the learnt detectors are set on
the training years.
"""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn
from torch.nn import functional as F

from aquadepth.train import device
from oceananomaly import heatwaves
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask

DEEPEST = 200  # metres
QUANTILE = 0.99  # share of normal training cell-days below the threshold


def upper_levels() -> list[int]:
    return [k for k, z in enumerate(load_domain().depths_m) if z <= DEEPEST]


def _sea(score: np.ndarray) -> np.ndarray:
    return np.where(seafloor_mask()[0], score, np.nan).astype("float32")


class Detector:
    name = ""
    context = 0  # days needed before a day can be scored

    def fit(self, baseline, years: list[int], series, log=print) -> "Detector":
        return self

    def scores(self, anomaly: np.ndarray, days: np.ndarray, baseline) -> np.ndarray:
        raise NotImplementedError

    def flags(self, anomaly: np.ndarray, days: np.ndarray, baseline) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return self.scores(anomaly, days, baseline) >= 1.0

    def save(self, folder: Path) -> None:
        pass

    def load(self, folder: Path) -> "Detector":
        return self


class ZScore(Detector):
    """Largest departure from the day's normal, in units of its spread."""

    name = "zscore"

    def __init__(self, threshold: float = 2.5):
        self.threshold = threshold

    def scores(self, anomaly, days, baseline):
        z = np.abs(baseline.z(anomaly, days))[:, upper_levels()]
        return _sea(np.fmax.reduce(z, axis=1) / self.threshold)


class Heatwave(Detector):
    """Warm events that last: the Hobday definition at every upper depth."""

    name = "heatwave"
    context = 15

    def scores(self, anomaly, days, baseline):
        levels = upper_levels()
        values = anomaly[:, levels]
        mean, warm = baseline.at("mean", days)[:, levels], baseline.at("warm", days)[:, levels]
        ratio = heatwaves.intensity(values, mean, warm)
        with np.errstate(invalid="ignore"):
            inside = heatwaves.events(values > warm)
        # in an event the score is at least the threshold, outside it stays just under
        score = np.where(inside, np.maximum(ratio, 1.0), np.minimum(ratio, 0.99))
        return _sea(np.fmax.reduce(score, axis=1))


class Forest(Detector):
    """Isolation Forest on the whole upper column: unusual combinations, not only large values."""

    name = "forest"

    def __init__(self, samples: int = 200_000, trees: int = 200, seed: int = 0):
        self.samples, self.trees, self.seed = samples, trees, seed
        self.model, self.middle, self.limit = None, 0.0, 1.0

    def _columns(self, z: np.ndarray) -> np.ndarray:
        """(day * cells, features): the normalised profile and how it changes with depth."""
        sea = seafloor_mask()[0]
        profile = np.nan_to_num(z[:, upper_levels()][:, :, sea]).astype("float32")
        columns = np.moveaxis(profile, 1, 2).reshape(-1, profile.shape[1])
        return np.concatenate([columns, np.diff(columns, axis=1)], axis=1)

    def fit(self, baseline, years, series, log=print):
        rng = np.random.default_rng(self.seed)
        pieces = []
        for year in years:
            days, anomaly = series(year)
            chosen = np.sort(rng.choice(len(days), min(len(days), 40), replace=False))
            columns = self._columns(baseline.z(np.asarray(anomaly[chosen], "float32"), days[chosen]))
            keep = min(len(columns), self.samples // len(years))
            pieces.append(columns[rng.choice(len(columns), keep, replace=False)])
        training = np.concatenate(pieces)
        self.model = IsolationForest(n_estimators=self.trees, max_samples=min(4096, len(training)),
                                     random_state=self.seed, n_jobs=-1).fit(training)
        score = -self.model.score_samples(training)
        self.middle, self.limit = float(np.median(score)), float(np.quantile(score, QUANTILE))
        log(f"forest fitted on {len(training)} columns")
        return self

    def scores(self, anomaly, days, baseline):
        columns = self._columns(baseline.z(anomaly, days))
        score = -self.model.score_samples(columns)
        sea = seafloor_mask()[0]
        out = np.full((len(days), *sea.shape), np.nan, "float32")
        out[:, sea] = ((score - self.middle) / max(self.limit - self.middle, 1e-6)).reshape(len(days), -1)
        return out

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "middle": self.middle, "limit": self.limit}, folder / "forest.joblib")

    def load(self, folder):
        stored = joblib.load(folder / "forest.joblib")  # a file this program wrote
        self.model, self.middle, self.limit = stored["model"], stored["middle"], stored["limit"]
        return self


class _Autoencoder(nn.Module):
    """Depth levels are the channels; time, latitude and longitude are convolved."""

    def __init__(self, levels: int, width: int = 32, code: int = 8):
        super().__init__()
        self.down1 = nn.Conv3d(levels, width, 3, padding=1)
        self.down2 = nn.Conv3d(width, 2 * width, 3, stride=(1, 2, 2), padding=1)
        self.down3 = nn.Conv3d(2 * width, 2 * width, 3, stride=(1, 2, 2), padding=1)
        self.squeeze = nn.Conv3d(2 * width, code, 1)
        self.widen = nn.Conv3d(code, 2 * width, 1)
        self.up1 = nn.Conv3d(2 * width, 2 * width, 3, padding=1)
        self.up2 = nn.Conv3d(2 * width, width, 3, padding=1)
        self.out = nn.Conv3d(width, levels, 3, padding=1)

    def forward(self, x):
        first = F.gelu(self.down1(x))
        second = F.gelu(self.down2(first))
        coded = self.squeeze(F.gelu(self.down3(second)))
        up = F.interpolate(F.gelu(self.widen(coded)), size=second.shape[-3:], mode="trilinear")
        up = F.interpolate(F.gelu(self.up1(up)), size=first.shape[-3:], mode="trilinear")
        return self.out(F.gelu(self.up2(up)))


class Autoencoder(Detector):
    """A spatio-temporal autoencoder of normal days: what it cannot rebuild is unusual."""

    name = "autoencoder"

    def __init__(self, window: int = 5, patch: int = 32, steps: int = 1500, batch: int = 8, lr: float = 0.001,
                 seed: int = 0):
        self.window, self.patch, self.steps, self.batch, self.lr, self.seed = window, patch, steps, batch, lr, seed
        self.context = window - 1
        self.network, self.limit = None, 1.0

    def _blocks(self, baseline, years, series, rng, log):
        """(z-scores, validity) of a few short runs of days from each training year."""
        out = []
        for year in years:
            days, anomaly = series(year)
            for start in np.sort(rng.choice(len(days) - self.window, 12, replace=False)):
                chosen = np.arange(start, start + self.window)
                z = baseline.z(np.asarray(anomaly[chosen], "float32"), days[chosen])[:, upper_levels()]
                out.append(np.clip(z, -8, 8))
        return out

    def _errors(self, z: np.ndarray) -> np.ndarray:
        """(lat, lon) reconstruction error of the last day of one run (day, level, lat, lon)."""
        x = torch.from_numpy(np.nan_to_num(z).astype("float32")).permute(1, 0, 2, 3)[None].to(device())
        with torch.no_grad():
            rebuilt = self.network(x)[0, :, -1].cpu().numpy()
        truth = z[-1]
        valid = np.isfinite(truth)
        square = np.where(valid, (rebuilt - np.nan_to_num(truth)) ** 2, 0.0)
        with np.errstate(invalid="ignore"):
            return square.sum(axis=0) / valid.sum(axis=0)

    def fit(self, baseline, years, series, log=print):
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        blocks = self._blocks(baseline, years, series, rng, log)
        levels, rows, columns = blocks[0].shape[1:]
        h, w = min(self.patch, rows), min(self.patch, columns)
        self.network = _Autoencoder(levels).to(device())
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=self.lr)
        for step in range(self.steps):
            batch = []
            for _ in range(self.batch):
                block = blocks[rng.integers(len(blocks))]
                r, c = rng.integers(rows - h + 1), rng.integers(columns - w + 1)
                batch.append(block[:, :, r:r + h, c:c + w])
            x = torch.from_numpy(np.stack(batch).astype("float32")).permute(0, 2, 1, 3, 4).to(device())
            valid = torch.isfinite(x)
            x = torch.nan_to_num(x)
            optimiser.zero_grad(set_to_none=True)
            loss = (((self.network(x) - x) ** 2) * valid).sum() / valid.sum().clamp(min=1)
            loss.backward()
            optimiser.step()
            if (step + 1) % max(self.steps // 5, 1) == 0:
                log(f"autoencoder step {step + 1}: loss {float(loss.detach()):.3f}")
        self.network.eval()
        errors = np.concatenate([self._errors(b)[seafloor_mask()[0]] for b in blocks])
        self.limit = float(np.nanquantile(errors, QUANTILE))
        return self

    def scores(self, anomaly, days, baseline):
        z = np.clip(baseline.z(anomaly, days)[:, upper_levels()], -8, 8)
        out = np.full((len(days), *z.shape[-2:]), np.nan, "float32")
        self.network.to(device()).eval()
        for t in range(self.window - 1, len(days)):
            out[t] = self._errors(z[t - self.window + 1:t + 1]) / self.limit
        return _sea(out)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"network": {k: v.cpu() for k, v in self.network.state_dict().items()}, "limit": self.limit,
                    "window": self.window, "levels": len(upper_levels())}, folder / "autoencoder.pt")

    def load(self, folder):
        stored = torch.load(folder / "autoencoder.pt", map_location="cpu", weights_only=True)
        self.window, self.limit = stored["window"], stored["limit"]
        self.context = self.window - 1
        self.network = _Autoencoder(stored["levels"])
        self.network.load_state_dict(stored["network"])
        self.network.to(device()).eval()
        return self


def all_detectors(**overrides) -> dict[str, Detector]:
    """Every detector, ready to fit or load."""
    made = [ZScore(), Heatwave(), Forest(**overrides.get("forest", {})),
            Autoencoder(**overrides.get("autoencoder", {}))]
    return {d.name: d for d in made}
