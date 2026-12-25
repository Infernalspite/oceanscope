"""AquaDepth's hybrid encoder: convolutions for local structure, a vision transformer for the basin.

The convolutional stem brings the maps to quarter resolution (tokens of one degree). Transformer
blocks let every token see every other one, so the estimate at a point can use the state of the
whole basin. Each token is squeezed through a small latent vector: that is the embedding of the
satellite state. The season and the climate indices modulate the transformer (FiLM).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from aquadepth import data
from aquadepth.nets import ConvEncoder, Decoder, DepthHeads, pad_to
from aquadepth.train import GridModel
from oceandata.domain import load_domain

CONDITIONS = 4  # doy_sin, doy_cos, oni, dmi: the first four context maps


def sincos_positions(rows: int, columns: int, width: int, device) -> torch.Tensor:
    """(rows * columns, width) fixed two-dimensional position code."""
    quarter = width // 4
    scale = torch.exp(-math.log(10_000.0) * torch.arange(quarter, device=device) / quarter)
    y = torch.arange(rows, device=device)[:, None] * scale
    x = torch.arange(columns, device=device)[:, None] * scale
    y = torch.cat([y.sin(), y.cos()], dim=1)[:, None, :].expand(rows, columns, 2 * quarter)
    x = torch.cat([x.sin(), x.cos()], dim=1)[None, :, :].expand(rows, columns, 2 * quarter)
    return torch.cat([y, x], dim=2).reshape(rows * columns, 4 * quarter)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.queries_keys_values = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.weights: torch.Tensor | None = None
        self.keep_weights = False

    def forward(self, x):
        batch, tokens, width = x.shape
        q, k, v = self.queries_keys_values(x).reshape(batch, tokens, 3, self.heads, width // self.heads).permute(
            2, 0, 3, 1, 4)
        if self.keep_weights:  # for the explanations; the fast path does not build the matrix
            weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
            self.weights = weights.detach()
            mixed = weights @ v
        else:
            mixed = F.scaled_dot_product_attention(q, k, v)
        return self.out(mixed.transpose(1, 2).reshape(batch, tokens, width))


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.before_attention = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.before_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attention(self.before_attention(x))
        return x + self.mlp(self.before_mlp(x))


class HybridEncoder(nn.Module):
    """Maps to full-resolution features and a grid of latent vectors."""

    def __init__(self, inputs: int, width: int, dim: int, depth: int, heads: int, token: int, latent: int,
                 context_start: int | None, dropout: float = 0.0):
        super().__init__()
        self.token = token
        self.multiple = 4 * token
        self.context_start = context_start
        self.stem = ConvEncoder(inputs, width, blocks=2, dropout=dropout)
        self.to_tokens = nn.Conv2d(4 * width, dim, token, stride=token)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.to_latent = nn.Linear(dim, latent)
        self.from_latent = nn.Linear(latent, dim)
        self.from_tokens = nn.ConvTranspose2d(dim, 4 * width, token, stride=token)
        self.decoder = Decoder(width, dropout)
        self.film = None
        if context_start is not None:
            self.film = nn.Linear(CONDITIONS, 2 * dim)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x):
        rows, columns = x.shape[-2:]
        x = pad_to(x, self.multiple)
        fine, half, quarter = self.stem(x)
        grid = self.to_tokens(quarter)
        high, wide = grid.shape[-2:]
        tokens = grid.flatten(2).transpose(1, 2)
        tokens = tokens + sincos_positions(high, wide, tokens.shape[-1], tokens.device).to(tokens.dtype)
        if self.film is not None:
            # these context maps are constant over the grid: one value per sample
            conditions = x[:, self.context_start:self.context_start + CONDITIONS, 0, 0]
            scale, shift = self.film(conditions).chunk(2, dim=1)
            tokens = tokens * (1 + scale[:, None]) + shift[:, None]
        for block in self.blocks:
            tokens = block(tokens)
        latent = self.to_latent(self.norm(tokens))
        back = self.from_latent(latent).transpose(1, 2).reshape(x.shape[0], -1, high, wide)
        # the transformer's view is added to the local features, not put in their place
        quarter = quarter + self.from_tokens(back)
        features = self.decoder(fine, half, quarter)[..., :rows, :columns]
        return features, latent.transpose(1, 2).reshape(x.shape[0], -1, high, wide)


class Hybrid(nn.Module):
    def __init__(self, inputs: int, settings: dict, context_start: int | None, outputs: int = 1):
        super().__init__()
        width = settings["width"]
        self.encoder = HybridEncoder(inputs, width, settings["dim"], settings["depth"], settings["heads"],
                                     settings["token"], settings["latent"], context_start,
                                     settings.get("dropout", 0.0))
        self.heads = DepthHeads(width, len(load_domain().depths_m), outputs=outputs)

    def forward(self, x):
        features, _ = self.encoder(x)
        return self.heads(features)


class HybridModel(GridModel):
    """CNN-ViT, optionally started from masked-autoencoder weights (`pretrained`)."""

    name = "vit"

    def build(self, inputs: int):
        context = len(data.config()["context"])
        start = inputs - context if self.settings.get("conditioning", True) else None
        network = Hybrid(inputs, self.settings, start, len(self.settings.get("quantiles") or [0]))
        weights = self.settings.get("pretrained")
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            network.encoder.load_state_dict(state)
        return network

    def save(self, path=None):
        # the pretrained weights are already inside the trained network
        kept = self.settings.pop("pretrained", None)
        try:
            super().save(path)
        finally:
            if kept:
                self.settings["pretrained"] = kept

    @torch.no_grad()
    def embedding(self, cubes: data.Cubes, day):
        """(latent, rows, columns) embedding of one day."""
        from aquadepth.train import device

        self.network.to(device()).eval()
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        _, latent = self.network.encoder(x)
        return latent[0].float().cpu().numpy()
