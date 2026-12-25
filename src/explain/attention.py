"""Where the transformer and the graph network looked.

Attention is not a full explanation: it shows which places or floats information was drawn from,
not what was done with it. It is shown next to the attribution methods, not instead of them.
"""

import numpy as np
import pandas as pd
import torch

from aquadepth import correction
from aquadepth.train import device
from oceandata.domain import load_domain


def rollout(matrices: list[torch.Tensor]) -> torch.Tensor:
    """Attention rollout: (tokens, tokens) influence through all layers, residual paths included."""
    total = None
    for weights in matrices:
        layer = weights.mean(dim=1)[0]  # average the heads
        layer = 0.5 * layer + 0.5 * torch.eye(layer.shape[0], device=layer.device)
        layer = layer / layer.sum(dim=-1, keepdim=True)
        total = layer if total is None else layer @ total
    return total


@torch.no_grad()
def basin_attention(model, cubes, day, i: int, j: int) -> np.ndarray:
    """(lat, lon) share of attention that the token holding cell (i, j) takes from each place."""
    encoder = model.network.to(device()).eval().encoder
    blocks = [block.attention for block in encoder.blocks]
    for block in blocks:
        block.keep_weights = True
    try:
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        _, latent = encoder(x)
        influence = rollout([block.weights for block in blocks])
    finally:
        for block in blocks:
            block.keep_weights = False
            block.weights = None
    high, wide = latent.shape[-2:]
    size = 4 * encoder.token  # grid cells per token
    token = min(i // size, high - 1) * wide + min(j // size, wide - 1)
    shares = influence[token].reshape(1, 1, high, wide)
    grid = torch.nn.functional.interpolate(shares.float(), scale_factor=size, mode="nearest")[0, 0]
    return grid[: x.shape[-2], : x.shape[-1]].cpu().numpy()


@torch.no_grad()
def float_attention(method: "correction.GraphCorrection", obs: dict, context: np.ndarray, lat: float,
                    lon: float, day: int, predicted: np.ndarray) -> list[dict]:
    """The floats the graph network listened to for one query point, strongest first."""
    if not len(context):
        return []
    network = method.network.to(device()).eval()
    nodes, edges, features, _fade = correction.build_graph(
        obs, context, np.array([lat]), np.array([lon]), predicted[None], day, method.settings, method.scale)
    nodes, edges, features = (torch.from_numpy(v).to(device()) for v in (nodes, edges, features))
    h = network.encode(nodes)
    weights = None
    for conv, norm in zip(network.convs, network.norms):
        out, (index, alpha) = conv(norm(h), edges, features, return_attention_weights=True)
        h = h + torch.relu(out)
        weights = (index, alpha.mean(dim=1))
    if weights is None:
        return []
    index, alpha = weights
    query = len(context)
    mine = index[1] == query
    rows = []
    for source, weight in zip(index[0][mine].tolist(), alpha[mine].tolist()):
        member = context[source]
        rows.append({"platform": str(obs["platform"][member]), "lat": float(obs["lat"][member]),
                     "lon": float(obs["lon"][member]), "age_days": int(day - obs["day"][member]),
                     "weight": float(weight),
                     "distance_km": float(correction.step_km(lat, lon, obs["lat"][member], obs["lon"][member]))})
    return sorted(rows, key=lambda r: -r["weight"])


def float_attention_at(model, method, table: pd.DataFrame, day, i: int, j: int) -> list[dict]:
    """The floats behind the graph correction of one cell on one day."""
    if method is None or method.name != "gnn" or not len(table):
        return []
    day = np.datetime64(day, "D")
    cubes = model.cubes([int(str(day)[:4])])
    base = model.predictor(cubes)(day)
    if base is None:
        return []
    predicted = (base - cubes.climatology([day])[0])[:, i, j]
    obs = correction.arrays(table)
    number = int(day.astype("int64"))
    context = correction.context_for(obs, number, correction.window_of(method))
    domain = load_domain()
    return float_attention(method, obs, context, float(domain.lat[i]), float(domain.lon[j]), number, predicted)
