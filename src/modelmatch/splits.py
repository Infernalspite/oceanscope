"""Time splits, with the guard gap already applied."""

from datetime import date, timedelta
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"


def load_splits(path: Path = DEFAULT_PATH) -> dict[str, tuple[date, date]]:
    """Return {name: (first usable day, last day)}."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    gap = timedelta(days=cfg["gap_days"])
    out = {}
    for name, span in cfg["splits"].items():
        start = span["start"] + gap if name in cfg["gap_applies_to"] else span["start"]
        out[name] = (start, span["end"])
    return out
