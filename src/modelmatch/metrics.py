"""Error statistics by depth and group, accumulated in batches so that whole fields can be scored."""

from collections import defaultdict

import numpy as np
import pandas as pd

from oceandata.domain import load_domain

# depth bands (m) reported besides single depths; 50-200 m is where the gate is decided
BANDS = {"0-30 m": (0, 30), "50-200 m": (50, 200), "300-1000 m": (300, 1000), "0-1000 m": (0, 1000)}
_SUMS = ("n", "e", "ae", "ee", "o", "p", "oo", "pp", "op", "cc", "a", "b", "aa", "bb", "ab")


class Accumulator:
    """Running sums per group and depth.

    `add` takes predicted, observed and climatological temperature as (samples, depths); entries
    where any of the three is missing are left out.
    """

    def __init__(self):
        self.depths = load_domain().depths_m
        self.sums = defaultdict(lambda: np.zeros((len(_SUMS), len(self.depths))))

    def add(self, group: str, predicted: np.ndarray, observed: np.ndarray, climatology: np.ndarray) -> None:
        predicted, observed, climatology = (np.asarray(v, "float64") for v in (predicted, observed, climatology))
        valid = np.isfinite(predicted) & np.isfinite(observed) & np.isfinite(climatology)
        p, o, c = (np.where(valid, v, 0.0) for v in (predicted, observed, climatology))
        error = p - o
        a, b = p - c, o - c  # predicted and observed anomaly
        terms = (valid, error, np.abs(error), error**2, o, p, o * o, p * p, o * p, b * b, a, b, a * a, b * b,
                 a * b)
        self.sums[group] += np.stack([t.sum(axis=0) for t in terms])

    def add_labelled(self, labels: dict, predicted, observed, climatology) -> None:
        """Add samples under "all" and under every value of every label column."""
        self.add("all", predicted, observed, climatology)
        for name, values in labels.items():
            values = np.asarray(values)
            for value in np.unique(values):
                chosen = values == value
                self.add(f"{name}:{value}", predicted[chosen], observed[chosen], climatology[chosen])

    def table(self) -> pd.DataFrame:
        """One row per group and depth (or depth band)."""
        rows = []
        depths = np.asarray(self.depths)
        for group, sums in self.sums.items():
            columns = [(f"{z} m", sums[:, k]) for k, z in enumerate(depths)]
            columns += [(band, sums[:, (depths >= low) & (depths <= high)].sum(axis=1))
                        for band, (low, high) in BANDS.items()]
            for level, column in columns:
                stats = statistics(dict(zip(_SUMS, column)))
                if stats:
                    rows.append({"group": group, "depth": level, **stats})
        return pd.DataFrame(rows)


def _correlation(n, x, y, xx, yy, xy) -> float:
    covariance = xy - x * y / n
    spread = np.sqrt(max(xx - x * x / n, 0.0) * max(yy - y * y / n, 0.0))
    return float(covariance / spread) if spread > 0 else float("nan")


def statistics(s: dict) -> dict | None:
    n = s["n"]
    if n < 1:
        return None
    total = s["oo"] - s["o"] ** 2 / n
    return {
        "n": int(n),
        "rmse": float(np.sqrt(s["ee"] / n)),
        "mae": float(s["ae"] / n),
        "bias": float(s["e"] / n),
        "correlation": _correlation(n, s["p"], s["o"], s["pp"], s["oo"], s["op"]),
        "anomaly_correlation": _correlation(n, s["a"], s["b"], s["aa"], s["bb"], s["ab"]),
        "r2": float(1 - s["ee"] / total) if total > 0 else float("nan"),
        # 1 is perfect, 0 no better than the climatology, negative worse
        "skill": float(1 - s["ee"] / s["cc"]) if s["cc"] > 0 else float("nan"),
    }
