"""Are the derived products right? Compare them with Argo profiles and INCOIS value-added grids."""

from datetime import date

import numpy as np
import pandas as pd

from modelmatch import report
from oceandata import profiles
from oceandata.domain import load_domain
from oceandata.incois import VALUE_ADDED, read
from oceantime import derived

# ours -> (INCOIS variable, factor that brings theirs into our units). HTCNT is J/m2 times 1e-8.
INCOIS_NAMES = {"d20": ("D20", 1.0), "d26": ("D26", 1.0), "ohc300": ("HTCNT", 0.1), "ild": ("ILD", 1.0),
                "mld": ("MLD", 1.0)}


def _skill(ours: np.ndarray, theirs: np.ndarray) -> dict:
    valid = np.isfinite(ours) & np.isfinite(theirs)
    if valid.sum() < 3:
        return {"n": int(valid.sum()), "bias": np.nan, "rmse": np.nan, "correlation": np.nan}
    a, b = ours[valid], theirs[valid]
    spread = a.std() > 0 and b.std() > 0
    return {"n": int(valid.sum()), "bias": float(np.mean(a - b)), "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
            "correlation": float(np.corrcoef(a, b)[0, 1]) if spread else np.nan}


def _columns(temperature: np.ndarray, salinity: np.ndarray | None, lat, lon) -> dict:
    """Derived products of profiles given as (depth, profile)."""
    out = {"d20": derived.isotherm_depth(temperature, 20.0), "d26": derived.isotherm_depth(temperature, 26.0),
           "ohc300": derived.heat_content(temperature, 300.0) / 1e9,
           "ild": derived.isothermal_layer_depth(temperature)}
    if salinity is not None:
        out["mld"] = derived.mixed_layer_depth(temperature, salinity, lat, lon)
    return out


def against_argo(get, samples: pd.DataFrame, salinity=None) -> pd.DataFrame:
    """Products of each float profile against products of the field at the same cell and day.

    `get(day) -> (depth, lat, lon)`; `salinity(day)` the same or None.
    """
    observed, salty = profiles.temperatures(samples), profiles.salinities(samples)
    ours: dict[str, list] = {}
    theirs: dict[str, list] = {}
    domain = load_domain()
    for day, group in samples.groupby("day"):
        when = np.datetime64(day, "D")
        field = get(when)
        if field is None:
            continue
        rows, i, j = group.index.to_numpy(), group.i.to_numpy(), group.j.to_numpy()
        salt = salinity(when) if salinity is not None else None
        model = _columns(field[:, i, j], None if salt is None else salt[:, i, j], domain.lat[i], domain.lon[j])
        seen = _columns(observed[rows].T, salty[rows].T, group.lat.to_numpy(), group.lon.to_numpy())
        for name, values in model.items():
            ours.setdefault(name, []).append(values)
            theirs.setdefault(name, []).append(seen[name])
    return pd.DataFrame([{"product": n, **_skill(np.concatenate(ours[n]), np.concatenate(theirs[n]))}
                         for n in ours])


def against_incois(get, months: np.ndarray, salinity=None, folder=None, every: int = 5) -> pd.DataFrame:
    """Monthly means on INCOIS's one-degree boxes."""
    names = tuple(v for v, _ in INCOIS_NAMES.values())
    grid = read(VALUE_ADDED, names, folder)
    if grid is None:
        return pd.DataFrame()
    domain = load_domain()
    stamps = grid["time"].astype("datetime64[M]")
    lat_half = 0.5 * float(np.median(np.diff(grid["lat"]))) if len(grid["lat"]) > 1 else 0.5
    inside_lat = [a for a, v in enumerate(grid["lat"]) if np.any(np.abs(domain.lat - v) <= lat_half)]
    inside_lon = [b for b, v in enumerate(grid["lon"]) if np.any(np.abs(domain.lon - v) <= lat_half)]
    ours: dict[str, list] = {}
    theirs: dict[str, list] = {}
    for month in months[np.isin(months, stamps)]:
        days = np.arange(month.astype("datetime64[D]"), (month + 1).astype("datetime64[D]"))[::every]
        daily: dict[str, list] = {}
        for day in days:
            field = get(day)
            if field is None:
                continue
            salt = salinity(day) if salinity is not None else None
            found = _columns(field, salt, domain.lat[:, None], domain.lon[None, :])
            for name, values in found.items():
                daily.setdefault(name, []).append(values)
        for name, stack in daily.items():
            variable, factor = INCOIS_NAMES[name]
            stack = np.stack(stack)
            for a in inside_lat:
                for b in inside_lon:
                    cells = stack[:, np.abs(domain.lat - grid["lat"][a]) <= lat_half]
                    cells = cells[:, :, np.abs(domain.lon - grid["lon"][b]) <= lat_half]
                    finite = cells[np.isfinite(cells)]
                    ours.setdefault(name, []).append(finite.mean() if finite.size else np.nan)
                    values = grid[variable][stamps == month][:, a, b]
                    theirs.setdefault(name, []).append(
                        factor * values[np.isfinite(values)].mean() if np.isfinite(values).any() else np.nan)
    return pd.DataFrame([{"product": n, **_skill(np.array(ours[n]), np.array(theirs[n]))} for n in ours])


def write_report(tables: dict, notes: list[str] | None = None) -> None:
    lines = ["# Derived products checked against observations", "", f"Written {date.today()}.", "",
             ("Units: D20, D26, ILD and MLD in metres; heat content of the top 300 m in GJ/m². "
              "Bias is ours minus theirs."), *(notes or [])]
    for title, table in tables.items():
        lines += ["", f"## {title}", "", "| Product | n | Bias | RMSE | Correlation |", "|---|---|---|---|---|"]
        lines += [f"| {r.product} | {r.n} | {r.bias:+.3f} | {r.rmse:.3f} | {r.correlation:.2f} |"
                  for r in table.itertuples()]
    report.REPORTS.mkdir(exist_ok=True)
    (report.REPORTS / "derived_products.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
