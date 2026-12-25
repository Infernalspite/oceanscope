"""Pull the reconstruction toward recent float observations, fading with distance and age.

The base model's error at a float (the residual) is spread to the places around it. Two ways:
optimal interpolation, and a graph attention network over floats and query points. Floats are split
by ID: "correction" floats may be used, "scoring" floats are only ever predicted.
"""

import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from aquadepth import baselines, data, registry
from aquadepth.train import device
from modelmatch import evaluate
from modelmatch.splits import load_splits
from oceandata import profiles
from oceandata.domain import load_domain
from oceandata.masks import region_of, seafloor_mask
from oceandata.runner import DATA

RESIDUALS = DATA / "processed" / "residuals"


def depth_count() -> int:
    return len(load_domain().depths_m)


def distance_km(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Great-circle distances between two sets of points: (len a, len b)."""
    a_lat, a_lon = np.radians(np.asarray(lat_a, "float64"))[:, None], np.radians(np.asarray(lon_a, "float64"))[:, None]
    b_lat, b_lon = np.radians(np.asarray(lat_b, "float64"))[None], np.radians(np.asarray(lon_b, "float64"))[None]
    half = np.sin((b_lat - a_lat) / 2) ** 2 + np.cos(a_lat) * np.cos(b_lat) * np.sin((b_lon - a_lon) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(half, 0, 1)))


def step_km(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Great-circle distance between matching pairs of points."""
    a_lat, a_lon, b_lat, b_lon = (np.radians(np.asarray(v, "float64")) for v in (lat_a, lon_a, lat_b, lon_b))
    half = np.sin((b_lat - a_lat) / 2) ** 2 + np.cos(a_lat) * np.cos(b_lat) * np.sin((b_lon - a_lon) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(half, 0, 1)))


# ---------------------------------------------------------------- residuals
def residuals_for(model, samples: pd.DataFrame) -> pd.DataFrame:
    """For every profile: model anomaly at its cell, and observed minus model (degrees C)."""
    if not len(samples):
        return samples
    cubes = model.cubes(sorted({int(y) for y in samples.year}))
    available = set(cubes.days(require_target=False).tolist())
    domain = load_domain()
    observed = profiles.temperatures(samples)
    water = seafloor_mask()
    cycle = data.statistics()["target_cycle"]
    predicted = np.full_like(observed, np.nan)
    residual = np.full_like(observed, np.nan)
    for day, group in samples.groupby("day"):
        if pd.Timestamp(day).date() not in available:
            continue
        rows, i, j = group.index.to_numpy(), group.i.to_numpy(), group.j.to_numpy()
        anomaly = model.anomaly(cubes, day)[:, i, j].T
        normal = data.evaluate_cycle(cycle, np.array([day], "datetime64[D]"))[0][:, i, j].T
        predicted[rows] = anomaly
        residual[rows] = np.where(water[:, i, j].T, observed[rows] - normal - anomaly, np.nan)
    columns = {f"p{z}": predicted[:, k] for k, z in enumerate(domain.depths_m)}
    columns |= {f"r{z}": residual[:, k] for k, z in enumerate(domain.depths_m)}
    out = pd.concat([samples.reset_index(drop=True), pd.DataFrame(columns)], axis=1)
    return out[np.isfinite(residual).any(axis=1)].reset_index(drop=True)


def cross_fitted_residuals(model, folds: int = 3, log=print) -> pd.DataFrame:
    """Residuals on the training years from copies of the model that never saw those years.

    With `folds` = 0 the trained model itself is used; its errors on training years are smaller than
    on new years, so the correction learnt from them is weaker than it should be.
    """
    samples = evaluate.argo_samples("train")
    if folds == 0:
        return residuals_for(model, samples)
    years = data.training_years()
    parts = []
    for fold in range(folds):
        held = years[fold::folds]
        kept = [y for y in years if y not in held]
        chosen = samples[samples.year.isin(held)].reset_index(drop=True)
        if not len(chosen) or not kept:
            continue
        copy = registry.families()[model.name](model.seed, f"{model.variant}_fold{fold}", **model.settings)
        if copy.path().exists():
            copy = registry.load(model.name, copy.path().name)
        else:
            train = data.Cubes(kept, model.channels, tuple(model.settings["lags"]))
            log(f"fold {fold + 1} of {folds}: training without {held}")
            copy.fit(train, train.days(), log=log)
        parts.append(residuals_for(copy, chosen))
    return pd.concat(parts, ignore_index=True) if parts else samples.iloc[:0]


def arrays(table: pd.DataFrame) -> dict[str, np.ndarray]:
    depths = load_domain().depths_m
    return {
        "lat": table.lat.to_numpy("float64"), "lon": table.lon.to_numpy("float64"),
        "day": table.day.to_numpy().astype("datetime64[D]").astype("int64"),
        "platform": table.platform.to_numpy().astype(str), "scoring": table.scoring.to_numpy(bool),
        "quality": np.where(table["mode"].to_numpy() == "R", 0.5, 1.0),
        "residual": table[[f"r{z}" for z in depths]].to_numpy("float32"),
        "predicted": table[[f"p{z}" for z in depths]].to_numpy("float32"),
    }


def context_for(obs: dict, day: int, window: int, exclude: set | None = None) -> np.ndarray:
    """Correction profiles of the last `window` days, without the floats in `exclude`."""
    chosen = (~obs["scoring"]) & (obs["day"] <= day) & (obs["day"] > day - window)
    if exclude:
        chosen &= ~np.isin(obs["platform"], list(exclude))
    return np.flatnonzero(chosen)


# ---------------------------------------------------------------- optimal interpolation
class OptimalInterpolation:
    """Gauss-Markov estimate of the residual from nearby profiles, depth by depth."""

    name = "oi"

    def __init__(self, length_km: float = 250, days: float = 10, noise_ratio: float = 0.3, neighbours: int = 30):
        self.length_km, self.days, self.noise_ratio, self.neighbours = length_km, days, noise_ratio, neighbours

    def parameters(self) -> dict:
        return {"length_km": self.length_km, "days": self.days, "noise_ratio": self.noise_ratio,
                "neighbours": self.neighbours}

    def correct(self, obs: dict, context: np.ndarray, lat, lon, day: int) -> np.ndarray:
        """(queries, depths) correction; zero where there is nothing nearby."""
        out = np.zeros((len(lat), depth_count()), "float32")
        if not len(context):
            return out
        age = (day - obs["day"][context]) / self.days
        between = distance_km(obs["lat"][context], obs["lon"][context], obs["lat"][context], obs["lon"][context])
        to_query = distance_km(lat, lon, obs["lat"][context], obs["lon"][context])
        times = obs["day"][context] / self.days
        covariance = np.exp(-((between / self.length_km) ** 2) - (times[:, None] - times[None, :]) ** 2)
        cross = np.exp(-((to_query / self.length_km) ** 2) - age[None, :] ** 2)
        values = obs["residual"][context]
        noise = self.noise_ratio / obs["quality"][context]
        near = np.argsort(-cross, axis=1)[:, : self.neighbours]
        for q in range(len(lat)):
            index = near[q][cross[q, near[q]] > 1e-3]
            if not len(index):
                continue
            matrix = covariance[np.ix_(index, index)] + np.diag(noise[index])
            local = values[index]
            complete = np.isfinite(local).all(axis=0)
            if complete.any():  # depths every neighbour has share one solve
                weights = np.linalg.solve(matrix, cross[q, index])
                out[q, complete] = weights @ local[:, complete]
            for k in np.flatnonzero(~complete):
                have = np.flatnonzero(np.isfinite(local[:, k]))
                if len(have):
                    weights = np.linalg.solve(matrix[np.ix_(have, have)], cross[q, index[have]])
                    out[q, k] = weights @ local[have, k]
        return out


def tune_interpolation(obs: dict, days: np.ndarray, seed: int = 0) -> OptimalInterpolation:
    """Choose length, time scale and noise by predicting floats that were left out."""
    rng = np.random.default_rng(seed)
    picked = rng.choice(days, min(len(days), 60), replace=False)
    best, best_error = None, np.inf
    for length in (100, 200, 300, 500):
        for scale in (5, 10, 20):
            for noise in (0.1, 0.3, 1.0):
                method = OptimalInterpolation(length, scale, noise)
                error, count = 0.0, 0
                for day in picked:
                    targets = np.flatnonzero(obs["day"] == day)
                    context = context_for(obs, day, 2 * scale, set(obs["platform"][targets]))
                    guess = method.correct(obs, context, obs["lat"][targets], obs["lon"][targets], day)
                    miss = obs["residual"][targets] - guess
                    error += float(np.nansum(miss**2))
                    count += int(np.isfinite(miss).sum())
                if count and error / count < best_error:
                    best, best_error = method, error / count
    return best or OptimalInterpolation()


# ---------------------------------------------------------------- graph attention network
NODE_FEATURES = 3 * 15 + 7
EDGE_FEATURES = 5


def build_graph(obs: dict, context: np.ndarray, lat, lon, predicted: np.ndarray, day: int, settings: dict,
                scale: np.ndarray) -> tuple:
    """Nodes: context profiles then query points. Edges run from profiles to their neighbours."""
    n, q = len(context), len(lat)
    window, radius, k = settings["window_days"], settings["radius_km"], settings["neighbours"]
    all_lat = np.concatenate([obs["lat"][context], lat])
    all_lon = np.concatenate([obs["lon"][context], lon])
    age = np.concatenate([(day - obs["day"][context]) / window, np.zeros(q)])
    nodes = np.zeros((n + q, NODE_FEATURES), "float32")
    residual = obs["residual"][context] / scale
    nodes[:n, :15] = np.nan_to_num(residual)
    nodes[:n, 15:30] = np.isfinite(residual)
    nodes[:n, 30:45] = np.nan_to_num(obs["predicted"][context] / scale)
    nodes[n:, 30:45] = np.nan_to_num(predicted / scale)
    angle = 2 * np.pi * (day % 365.25) / 365.25
    nodes[:, 45] = (all_lat - 17.5) / 12.5
    nodes[:, 46] = (all_lon - 75) / 30
    nodes[:, 47] = np.sin(angle)
    nodes[:, 48] = np.cos(angle)
    nodes[:, 49] = age
    nodes[:n, 50] = obs["quality"][context]
    nodes[n:, 51] = 1.0  # marks the query points

    fade = np.zeros((q, 2), "float32") + np.array([10.0, 10.0])  # (distance, age) of the nearest profile
    sources, targets = [], []
    if n:
        distance = distance_km(all_lat, all_lon, obs["lat"][context], obs["lon"][context])
        ages = age[:n]
        ranking = np.sqrt(distance**2 + (ages[None, :] * radius / 2) ** 2)
        ranking[np.arange(n), np.arange(n)] = np.inf  # no profile is its own neighbour
        ranking[distance > radius] = np.inf
        order = np.argsort(ranking, axis=1)[:, :k]
        usable = np.isfinite(np.take_along_axis(ranking, order, axis=1))
        rows = np.repeat(np.arange(n + q), order.shape[1])[usable.ravel()]
        sources, targets = order.ravel()[usable.ravel()], rows
        nearest = order[n:, 0]
        found = usable[n:, 0]
        fade[found, 0] = distance[np.arange(n, n + q)[found], nearest[found]] / radius
        fade[found, 1] = ages[nearest[found]]
    edges = np.array([sources, targets], "int64") if len(sources) else np.zeros((2, 0), "int64")
    a, b = edges
    step = step_km(all_lat[a], all_lon[a], all_lat[b], all_lon[b])
    features = np.stack([
        step / radius, (all_lat[a] - all_lat[b]) / 10, (all_lon[a] - all_lon[b]) / 10, age[a] - age[b],
        (region_of(all_lat[a], all_lon[a]) == region_of(all_lat[b], all_lon[b])).astype(float),
    ], axis=1).astype("float32") if len(a) else np.zeros((0, EDGE_FEATURES), "float32")
    return nodes, edges, features, fade


class GraphNetwork(nn.Module):
    def __init__(self, hidden: int, heads: int, layers: int):
        super().__init__()
        from torch_geometric.nn import GATv2Conv

        self.encode = nn.Sequential(nn.Linear(NODE_FEATURES, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=EDGE_FEATURES, add_self_loops=False)
            for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.decode = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 15))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        # how fast the correction dies away, learnt: in units of the graph radius and time window
        self.log_length = nn.Parameter(torch.tensor(-1.0))
        self.log_time = nn.Parameter(torch.tensor(0.0))

    def forward(self, nodes, edges, edge_features, queries: torch.Tensor, fade: torch.Tensor):
        h = self.encode(nodes)
        for conv, norm in zip(self.convs, self.norms):
            h = h + torch.relu(conv(norm(h), edges, edge_features))
        raw = self.decode(h[queries])
        weight = torch.exp(-((fade[:, 0] / self.log_length.exp()) ** 2) - (fade[:, 1] / self.log_time.exp()) ** 2)
        return raw * weight[:, None]


class GraphCorrection:
    name = "gnn"

    def __init__(self, settings: dict | None = None, seed: int = 0):
        self.settings = settings or data.config()["gnn"]
        self.seed = seed
        self.scale: np.ndarray | None = None
        self.network: GraphNetwork | None = None

    def _new(self) -> GraphNetwork:
        s = self.settings
        return GraphNetwork(s["hidden"], s["heads"], s["layers"])

    def _forward(self, graph: tuple, queries: int) -> torch.Tensor:
        nodes, edges, features, fade = (torch.from_numpy(np.ascontiguousarray(v)).to(device()) for v in graph)
        first = len(nodes) - queries
        index = torch.arange(first, len(nodes), device=device())
        return self.network(nodes, edges, features, index, fade)

    def fit(self, obs: dict, log=print, days: np.ndarray | None = None) -> "GraphCorrection":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        days = np.unique(obs["day"]) if days is None else days
        spread = np.sqrt(np.nanmean(obs["residual"] ** 2, axis=0))
        self.scale = np.maximum(np.nan_to_num(spread, nan=1.0), 0.05).astype("float32")
        self.network = self._new().to(device())
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=self.settings["lr"], weight_decay=0.01)
        for epoch in range(self.settings["epochs"]):
            total, steps = 0.0, 0
            for day in rng.permutation(days):
                here = np.flatnonzero(obs["day"] == day)
                if not len(here):
                    continue
                # predict some floats of the day from all the other floats
                held = set(rng.permutation(np.unique(obs["platform"][here]))[: max(len(here) // 2, 1)])
                targets = here[np.isin(obs["platform"][here], list(held))]
                context = context_for(obs, day, self.settings["window_days"], held)
                if not len(context) or not len(targets):
                    continue
                graph = build_graph(obs, context, obs["lat"][targets], obs["lon"][targets],
                                    obs["predicted"][targets], int(day), self.settings, self.scale)
                out = self._forward(graph, len(targets))
                wanted = torch.from_numpy(obs["residual"][targets] / self.scale).to(device())
                valid = torch.isfinite(wanted)
                loss = ((out - torch.nan_to_num(wanted)) ** 2 * valid).sum() / valid.sum().clamp(min=1)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimiser.step()
                total += float(loss.detach())
                steps += 1
            log(f"graph network epoch {epoch + 1}: error at held-out floats {total / max(steps, 1):.4f}")
        return self

    @torch.no_grad()
    def correct(self, obs: dict, context: np.ndarray, lat, lon, day: int, predicted: np.ndarray) -> np.ndarray:
        out = np.zeros((len(lat), 15), "float32")
        if not len(context):
            return out
        self.network.to(device()).eval()
        for start in range(0, len(lat), 4000):  # a whole field has about 11,000 query points
            piece = slice(start, start + 4000)
            graph = build_graph(obs, context, np.asarray(lat)[piece], np.asarray(lon)[piece], predicted[piece],
                                day, self.settings, self.scale)
            out[piece] = self._forward(graph, len(np.asarray(lat)[piece])).cpu().numpy() * self.scale
        return out

    def save(self, path=None):
        path = path or baselines.MODELS / f"gnn_seed{self.seed}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": self.settings, "seed": self.seed, "scale": torch.from_numpy(self.scale),
                    "network": {k: v.cpu() for k, v in self.network.state_dict().items()}}, path)
        return path

    @classmethod
    def load(cls, path=None):
        stored = torch.load(path or baselines.MODELS / "gnn_seed0.pt", map_location="cpu", weights_only=False)
        model = cls(stored["settings"], stored["seed"])
        model.scale = stored["scale"].numpy()
        model.network = model._new()
        model.network.load_state_dict(stored["network"])
        return model


# ---------------------------------------------------------------- choosing and applying
def apply_method(method, obs: dict, context: np.ndarray, lat, lon, day: int, predicted: np.ndarray) -> np.ndarray:
    if method is None:
        return np.zeros((len(lat), 15), "float32")
    if method.name == "oi":
        return method.correct(obs, context, lat, lon, day)
    return method.correct(obs, context, lat, lon, day, predicted)


def window_of(method) -> int:
    if method is None:
        return 0
    return int(2 * method.days) if method.name == "oi" else method.settings["window_days"]


def save_choice(method) -> None:
    baselines.MODELS.mkdir(parents=True, exist_ok=True)
    stored = {"method": "none" if method is None else method.name}
    if method is not None and method.name == "oi":
        stored["parameters"] = method.parameters()
    elif method is not None:  # saved under the seed of the model it corrects
        stored["file"] = f"gnn_seed{method.seed}.pt"
    (baselines.MODELS / "correction.json").write_text(json.dumps(stored), encoding="utf-8")


def load_choice():
    path = baselines.MODELS / "correction.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["method"] == "oi":
        return OptimalInterpolation(**stored["parameters"])
    if stored["method"] != "gnn":
        return None
    return GraphCorrection.load(baselines.MODELS / stored["file"])


def corrected_field(model, method, table: pd.DataFrame, day, base: np.ndarray | None = None) -> np.ndarray | None:
    """The model's temperature for one day, adjusted toward the correction floats around that day.

    `table` is a residual table that covers the days before `day`; `base` is the uncorrected field.
    """
    day = np.datetime64(day, "D")
    cubes = model.cubes([int(str(day)[:4])])
    if base is None:
        base = model.predictor(cubes)(day)
    if base is None or method is None or not len(table):
        return base
    obs = arrays(table)
    number = int(day.astype("int64"))
    context = context_for(obs, number, window_of(method))
    if not len(context):
        return base
    domain = load_domain()
    i, j = np.nonzero(seafloor_mask()[0])
    anomaly = base - cubes.climatology([day])[0]
    change = apply_method(method, obs, context, domain.lat[i], domain.lon[j], number, anomaly[:, i, j].T)
    out = base.copy()
    out[:, i, j] += change.T
    return out


def build_residual_table(model, split: str, log=print) -> pd.DataFrame:
    """Residuals of one split, stored so the platform can use them."""
    table = residuals_for(model, evaluate.argo_samples(split))
    if len(table):
        RESIDUALS.mkdir(parents=True, exist_ok=True)
        table.to_parquet(RESIDUALS / f"{model.variant}_{split}.parquet", index=False)
        log(f"residuals of {split}: {len(table):,} profiles")
    return table


def stored_residuals(model) -> pd.DataFrame:
    """Everything stored for this model, for correcting any day."""
    parts = [pd.read_parquet(p) for p in sorted(RESIDUALS.glob(f"{model.variant}_*.parquet"))
             if p.stem.removeprefix(f"{model.variant}_") in load_splits()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
