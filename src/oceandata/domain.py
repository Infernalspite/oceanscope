"""The common grid every dataset is harmonised to."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "domain.yaml"


@dataclass(frozen=True)
class Domain:
    lat: np.ndarray  # cell centres, degrees north
    lon: np.ndarray  # cell centres, degrees east
    depths_m: tuple[int, ...]


def _centres(low: float, high: float, step: float) -> np.ndarray:
    count = round((high - low) / step)
    return low + step * (np.arange(count) + 0.5)


def load_domain(path: Path = DEFAULT_PATH) -> Domain:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    step = cfg["resolution_deg"]
    return Domain(
        lat=_centres(cfg["latitude"]["min"], cfg["latitude"]["max"], step),
        lon=_centres(cfg["longitude"]["min"], cfg["longitude"]["max"], step),
        depths_m=tuple(cfg["depths_m"]),
    )
