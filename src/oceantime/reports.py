"""A written summary of one region over one period, with its figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceantime import NOTICE, cyclones, history, products

EVERY = 5  # days sampled for the time series of a long period
TABLE = ("sst", "d26", "d20", "tchp", "ohc300", "ild", "mld")
LABELS = {"sst": ("Sea surface temperature", "°C")} | products.PRODUCTS


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _values(field: np.ndarray, salinity: np.ndarray | None) -> dict:
    return {"sst": field[0], **products.compute(field, salinity)}


def regional(region: str, start, end, get, normal, folder: Path, salinity=None, tracks: pd.DataFrame | None = None,
             heatwave_share=None, every: int = EVERY) -> Path:
    """Write report.md and its figures into `folder`.

    `get(day)` and `normal(day)` return (depth, lat, lon) temperature or None; `salinity(day)` likewise.
    `heatwave_share(day, mask)` gives the share of the region in a surface heatwave, when known.
    """
    start, end = np.datetime64(start, "D"), np.datetime64(end, "D")
    days = np.arange(start, end + 1)[:: every if (end - start).astype(int) > 60 else 1]
    mask = history.region_mask(region)
    rows, profile, usual = [], [], []
    for day in days:
        field, reference = get(day), normal(day)
        if field is None or reference is None:
            continue
        salt = salinity(day) if salinity is not None else None
        here = {k: float(history.area_mean(v, mask)) for k, v in _values(field, salt).items()}
        then = {k: float(history.area_mean(v, mask)) for k, v in _values(reference, salt).items()}
        rows.append({"day": day, **here, **{f"normal_{k}": v for k, v in then.items()}})
        profile.append(history.area_mean(field, mask))
        usual.append(history.area_mean(reference, mask))
    if not rows:
        raise LookupError(f"no data between {start} and {end}")
    table = pd.DataFrame(rows)
    folder.mkdir(parents=True, exist_ok=True)
    plt = _figure()

    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for axis, name in zip(axes, ("sst", "ohc300", "d26")):
        label, units = LABELS[name]
        axis.plot(table.day, table[name], label="period")
        axis.plot(table.day, table[f"normal_{name}"], "--", label="normal")
        axis.set_ylabel(units)
        axis.set_title(label, fontsize=10)
        if name == "d26":
            axis.invert_yaxis()
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(folder / "series.png", dpi=130)
    plt.close(figure)

    depths = load_domain().depths_m
    figure, axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
    mean, reference = np.nanmean(profile, axis=0), np.nanmean(usual, axis=0)
    axes[0].plot(mean, depths, label="period")
    axes[0].plot(reference, depths, "--", label="normal")
    axes[0].set_xlabel("°C")
    axes[1].plot(mean - reference, depths)
    axes[1].axvline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("difference °C")
    axes[0].set_ylim(300, 0)
    axes[0].set_ylabel("depth m")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(folder / "profile.png", dpi=130)
    plt.close(figure)

    lines = [f"# {region.replace('_', ' ').title()}: {start} to {end}", "", f"**{NOTICE}**", "",
             f"{len(table)} days sampled. Region mean over {int(mask.sum())} sea cells.", "",
             "| Quantity | Period | Normal | Difference |", "|---|---|---|---|"]
    for name in TABLE:
        if name not in table:
            continue
        label, units = LABELS[name]
        now, before = table[name].mean(), table[f"normal_{name}"].mean()
        lines.append(f"| {label} ({units}) | {now:.2f} | {before:.2f} | {now - before:+.2f} |")
    lines += ["", "## Thermal structure", "", "![Mean profile](profile.png)", "", "## Through the period", "",
              "![Series](series.png)"]
    if heatwave_share is not None:
        shares = [(d, heatwave_share(d, mask)) for d in days]
        found = [s for _, s in shares if s is not None]
        if found:
            widespread = sum(s > 0.2 for s in found)
            lines += ["", "## Marine heatwaves", "",
                      (f"On {widespread} of {len(found)} sampled days more than a fifth of the region was in a "
                       f"surface marine heatwave; the largest share was {100 * max(found):.0f}%.")]
    if tracks is not None:
        inside = tracks[(tracks.time >= pd.Timestamp(start)) & (tracks.time <= pd.Timestamp(end) + pd.Timedelta("1D"))]
        passed = []
        domain = load_domain()
        sea = seafloor_mask()[0]
        for sid, path in inside.groupby("sid"):
            i = np.round((path.lat - domain.lat[0]) / 0.25).astype(int)
            j = np.round((path.lon - domain.lon[0]) / 0.25).astype(int)
            on = i.between(0, domain.lat.size - 1) & j.between(0, domain.lon.size - 1)
            if (mask & sea)[i[on], j[on]].any():
                wind = path.wind_kt.max()
                passed.append(f"| {path['name'].iloc[0]} | {path.time.min():%Y-%m-%d} | {path.time.max():%Y-%m-%d} "
                              f"| {cyclones.classify(wind)} |")
        lines += ["", "## Cyclones that crossed the region", ""]
        lines += ["| Name | From | To | Strongest |", "|---|---|---|---|", *passed] if passed else ["None."]
    path = folder / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    table.to_csv(folder / "series.csv", index=False)
    return path
