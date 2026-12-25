"""What the latent embedding of the satellite state has learnt: does it sort days by season and IOD?"""

import numpy as np
import pandas as pd

from aquadepth import data
from oceandata import indices
from oceandata.masks import seafloor_mask

IOD_LIMIT = 0.4  # degrees C of the Dipole Mode Index that mark a positive or negative event


def day_embeddings(model, cubes, days: np.ndarray) -> np.ndarray:
    """(days, latent): the embedding averaged over the sea."""
    water = seafloor_mask()[0]
    out = []
    for day in days:
        latent = model.embedding(cubes, day)
        rows, columns = latent.shape[1:]
        size = -(-water.shape[0] // rows)
        keep = np.array([[water[r * size:(r + 1) * size, c * size:(c + 1) * size].any()
                          for c in range(columns)] for r in range(rows)])
        out.append(latent[:, keep].mean(axis=1))
    return np.stack(out)


def principal_components(values: np.ndarray, count: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Projection on the main directions, and the share of the spread each one holds."""
    centred = values - values.mean(axis=0)
    _, strength, directions = np.linalg.svd(centred, full_matrices=False)
    share = strength**2 / np.sum(strength**2)
    return centred @ directions[:count].T, share[:count]


def labels(days: np.ndarray) -> pd.DataFrame:
    table = data.day_table(days)
    dmi, known = indices.daily(indices.dmi(), days)
    phase = np.where(dmi > IOD_LIMIT, "positive IOD", np.where(dmi < -IOD_LIMIT, "negative IOD", "neutral"))
    return table.assign(dmi=dmi, iod=np.where(known, phase, "unknown"))


def separation(points: np.ndarray, groups: np.ndarray) -> float:
    """Share of the spread of the embedding that lies between the groups (0 none, 1 all)."""
    centred = points - points.mean(axis=0)
    between = sum((groups == g).sum() * np.sum(centred[groups == g].mean(axis=0) ** 2)
                  for g in np.unique(groups))
    return float(between / np.sum(centred**2))


def explore(model, cubes, days: np.ndarray, figure_path=None) -> dict:
    values = day_embeddings(model, cubes, days)
    points, share = principal_components(values)
    table = labels(days).assign(x=points[:, 0], y=points[:, 1])
    result = {"explained": share.tolist(), "season": separation(values, table.season.to_numpy()),
              "iod": separation(values, table.iod.to_numpy()), "table": table}
    if figure_path is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for axis, column in zip(axes, ("season", "iod")):
            for name, group in table.groupby(column):
                axis.scatter(group.x, group.y, s=8, label=name)
            axis.set_title(f"Embedding by {column}")
            axis.set_xlabel(f"component 1 ({100 * share[0]:.0f}%)")
            axis.set_ylabel(f"component 2 ({100 * share[1]:.0f}%)")
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_path, dpi=130)
        plt.close(figure)
    return result
