"""Where one more float would help most, and what the floats we have are worth.

Next float: the estimate's uncertainty is treated as a field whose errors are alike over a few
hundred kilometres. The recent floats have already reduced it (the same Gauss-Markov rule as optimal
interpolation); each sea point is then scored by how much total variance one profile there would
remove. Data denial: take floats away from the correction and see how much the error grows.
"""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import correction, data
from modelmatch import evaluate, report
from oceandata.domain import load_domain
from oceandata.masks import inside_north_indian, seafloor_mask

SPACING = 4  # candidate and check points every fourth cell (1 degree)


def _points() -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the coarse sea points."""
    sea = seafloor_mask()[0] & inside_north_indian()
    rows, columns = np.meshgrid(np.arange(SPACING // 2, sea.shape[0], SPACING),
                                np.arange(SPACING // 2, sea.shape[1], SPACING), indexing="ij")
    keep = sea[rows, columns]
    return rows[keep], columns[keep]


def _alike(lat_a, lon_a, lat_b, lon_b, length_km: float) -> np.ndarray:
    return np.exp(-(correction.distance_km(lat_a, lon_a, lat_b, lon_b) / length_km) ** 2)


def next_float(uncertainty: np.ndarray, floats: pd.DataFrame, length_km: float = 250, days: float = 10,
               noise_ratio: float = 0.3, count: int = 10) -> dict:
    """Rank sea points by the variance one profile there would remove.

    `uncertainty` (lat, lon): spread of the estimate's error, degrees C. `floats`: columns lat, lon
    and age_days of the profiles already in hand.
    """
    domain = load_domain()
    rows, columns = _points()
    lat, lon = domain.lat[rows], domain.lon[columns]
    spread = np.nan_to_num(uncertainty[rows, columns], nan=float(np.nanmedian(uncertainty)))
    weight = np.cos(np.radians(lat))
    prior = _alike(lat, lon, lat, lon, length_km)
    if len(floats):
        seen_lat, seen_lon = floats.lat.to_numpy(), floats.lon.to_numpy()
        fade = np.exp(-(floats.age_days.to_numpy(float) / days) ** 2)
        between = _alike(seen_lat, seen_lon, seen_lat, seen_lon, length_km) * np.outer(fade, fade)
        np.fill_diagonal(between, 1.0)
        reach = _alike(lat, lon, seen_lat, seen_lon, length_km) * fade
        prior = prior - reach @ np.linalg.solve(between + noise_ratio * np.eye(len(floats)), reach.T)
    covariance = prior * np.outer(spread, spread)
    noise = noise_ratio * spread**2
    gain = (weight[:, None] * covariance**2).sum(axis=0) / (np.diag(covariance) + noise + 1e-12)
    full = np.full(uncertainty.shape, np.nan, "float32")
    for r, c, value in zip(rows, columns, gain):
        half = SPACING // 2
        full[r - half:r - half + SPACING, c - half:c - half + SPACING] = value
    full[~seafloor_mask()[0]] = np.nan
    order = np.argsort(gain)[::-1]
    best: list[dict] = []
    for k in order:
        # suggestions closer than a correlation length to a better one add nothing new
        if any(correction.step_km(lat[k], lon[k], b["lat"], b["lon"]) < length_km for b in best):
            continue
        best.append({"lat": float(lat[k]), "lon": float(lon[k]), "gain": float(gain[k]),
                     "uncertainty": float(spread[k])})
        if len(best) == count:
            break
    return {"gain": full, "best": best}


def recent_floats(table: pd.DataFrame, day, window: int = 10) -> pd.DataFrame:
    """Position and age of every profile of the `window` days up to `day`."""
    day = np.datetime64(day, "D")
    if not len(table):
        return pd.DataFrame({"lat": [], "lon": [], "age_days": []})
    stamps = table.time.to_numpy().astype("datetime64[D]")
    chosen = (stamps <= day) & (stamps > day - window)
    out = table.loc[chosen, ["lat", "lon"]].copy()
    out["age_days"] = (day - stamps[chosen]).astype(int)
    return out.reset_index(drop=True)


def data_denial(model, method, table: pd.DataFrame, samples: pd.DataFrame, fractions=(0, 0.25, 0.5, 0.75, 1),
                regions=("arabian_sea", "bay_of_bengal"), seed: int = 0, log=print) -> pd.DataFrame:
    """Error at the scoring floats as correction floats are withheld, at random and by region.

    `table` is the residual table the correction draws on; `samples` the scoring profiles to judge by.
    """
    rng = np.random.default_rng(seed)
    platforms = np.sort(table.platform[~table.scoring].unique())
    cases = []  # (label, profiles the correction may still use, region the score is limited to)
    for fraction in fractions:
        gone = rng.choice(platforms, round(fraction * len(platforms)), replace=False)
        cases.append((f"{round(100 * fraction)}% of floats withheld", table[~table.platform.isin(gone)], None))
    for region in regions:
        cases.append((f"all floats of {region.replace('_', ' ')} withheld", table[table.region != region], region))
    base_predictor = model.predictor(model.cubes(sorted({int(y) for y in samples.year})))
    base: dict = {}

    def uncorrected(day):
        if day not in base:
            base[day] = base_predictor(day)
        return base[day]

    rows = []
    for name, kept, region in cases:
        scored = samples if region is None else samples[samples.region == region].reset_index(drop=True)
        if not len(scored):
            continue
        accumulator, _ = evaluate.evaluate(
            lambda day, used=kept: correction.corrected_field(model, method, used, day, uncorrected(day)), scored)
        result = accumulator.table()
        everything = result[result.group == "all"].set_index("depth")
        row = {"case": name, "floats": int(kept.platform[~kept.scoring].nunique())}
        for band in ("50-200 m", "0-1000 m"):
            row[f"rmse {band}"] = float(everything.loc[band, "rmse"]) if band in everything.index else np.nan
        rows.append(row)
        log(f"{name}: RMSE 50-200 m {row['rmse 50-200 m']:.3f} °C")
    return pd.DataFrame(rows)


def typical_error() -> np.ndarray:
    """(lat, lon) spread of the anomaly from the training years, used before uncertainty is calibrated."""
    spread = data.statistics()["target_std"]
    sea = seafloor_mask()
    levels = [k for k, z in enumerate(load_domain().depths_m) if z <= 500]
    column = np.where(sea[levels], spread[levels][:, None, None], np.nan)
    return np.where(sea[0], np.nanmean(column, axis=0), np.nan)


def write_report(result: pd.DataFrame, split: str) -> None:
    lines = ["# Data denial: what the floats are worth", "", f"Written {date.today()}.", "",
             f"Scored on the scoring floats of {split}, which no correction uses.", "",
             "| Case | Correcting floats | RMSE 50-200 m (°C) | RMSE 0-1000 m (°C) |", "|---|---|---|---|"]
    lines += [f"| {r['case']} | {r['floats']} | {r['rmse 50-200 m']:.3f} | {r['rmse 0-1000 m']:.3f} |"
              for r in result.to_dict("records")]
    report.REPORTS.mkdir(exist_ok=True)
    (report.REPORTS / "data_denial.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result.to_csv(report.REPORTS / "data_denial.csv", index=False)
