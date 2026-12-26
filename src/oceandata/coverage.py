"""What has been downloaded and processed, for every dataset and year, with a map of each field."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from oceandata import process
from oceandata.masks import sea_mask
from oceandata.runner import DATA, ROOT

REPORTS = ROOT / "reports"
MONTH = ("2023-05-01", "2023-05-31")  # the month every dataset is checked end to end

# first and last day each source can provide (checked against the catalogues in December 2026)
AVAILABLE = {
    "glorys_thetao": ("1993-01-01", "2026-11-24"), "glorys_so": ("1993-01-01", "2026-11-24"),
    "glorys_uo": ("1993-01-01", "2026-11-24"), "glorys_vo": ("1993-01-01", "2026-11-24"),
    "glorys_surface": ("1993-01-01", "2026-11-24"), "armor3d_to": ("1993-01-01", "2025-06-30"),
    "armor3d_so": ("1993-01-01", "2025-06-30"), "bgc_chl": ("1993-01-01", "2026-10-31"),
    "bgc_o2": ("1993-01-01", "2026-10-31"), "bgc_no3": ("1993-01-01", "2026-10-31"),
    "ostia": ("1993-01-01", "2026-06-30"), "ostia_nrt": ("2026-01-01", "2026-12-23"),
    "duacs": ("1993-01-01", "2026-05-15"), "duacs_nrt": ("2026-01-01", "2026-12-24"),
    "sss_multiobs": ("1993-01-01", "2025-06-15"), "wind_l4": ("2007-01-11", "2026-08-21"),
    "wind_nrt": ("2026-01-01", "2026-12-23"), "ocean_colour": ("1997-09-06", "2026-12-17"),
    "ascat": ("2007-01-01", "2026-08-31"), "mur": ("2002-06-01", "2026-12-23"),
    "oscar": ("1993-01-01", "2026-01-16"), "oscar_interim": ("2026-01-17", "2026-12-02"),
    "oscar_nrt": ("2026-12-03", "2026-12-03"), "ccmp": ("1993-01-03", "2026-10-31"),
    "smap": ("2015-05-04", "2026-12-11"), "smos": ("2010-06-01", "2026-11-30"),
    "modis_chl": ("2002-07-04", "2026-05-30"),
}


def expected_days(source: str, year: int) -> int:
    first, last = (date.fromisoformat(d) for d in AVAILABLE[source])
    start, end = max(first, date(year, 1, 1)), min(last, date(year, 12, 31))
    return max((end - start).days + 1, 0)


def grid_coverage() -> pd.DataFrame:
    """One row per source and year: days present and the share of sea cells with a value."""
    sea = sea_mask()
    rows = []
    for source in process.SOURCES:
        first, last = (date.fromisoformat(d) for d in AVAILABLE[source])
        for year in range(first.year, last.year + 1):
            expected = expected_days(source, year)
            if not expected:
                continue
            row = {"source": source, "year": year, "expected_days": expected, "days": 0, "sea_filled": np.nan}
            ds = process.open_year(source, year)
            if ds is not None:
                name = "sst" if "sst" in ds else next(iter(ds.data_vars))
                field = ds[name]
                if "depth" in field.dims:
                    field = field.isel(depth=0)
                values = field.values
                row["days"] = int(values.shape[0])
                row["sea_filled"] = round(float(np.isfinite(values[:, sea]).mean()), 4)
                ds.close()
            row["complete"] = round(min(row["days"] / expected, 1.0), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def table_coverage() -> pd.DataFrame:
    """Rows per year of every profile and surface table."""
    rows = []
    for folder in ("profiles", "surface"):
        for path in sorted((DATA / "processed" / folder).glob("*.parquet")):
            table = pd.read_parquet(path, columns=["time", "platform"])
            for year, group in table.groupby(table.time.dt.year):
                rows.append({"table": path.stem, "year": int(year), "rows": len(group),
                             "platforms": int(group.platform.nunique())})
    return pd.DataFrame(rows)


def small_files() -> list[str]:
    lines = []
    for name, path in (("ONI", "oni/oni.ascii.txt"), ("DMI", "dmi/dmi.had.long.data"),
                       ("IBTrACS", "ibtracs/ibtracs_north_indian.csv"),
                       ("Bathymetry", "bathymetry/etopo2022_1arcmin.nc"),
                       ("GLORYS static", "glorys_static/static.nc")):
        file = DATA / "raw" / path
        state = f"{file.stat().st_size / 1e6:.2f} MB" if file.exists() else "missing"
        lines.append(f"- {name}: {state}")
    for folder in sorted((DATA / "raw" / "incois").glob("*")):
        files = [p for p in folder.glob("*") if p.suffix in (".nc", ".csv")]  # not pieces still arriving
        lines.append(f"- INCOIS `{folder.name}`: {len(files)} files")
    return lines


def plot_heatmap(table: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = table.pivot(index="source", columns="year", values="complete")
    figure, axis = plt.subplots(figsize=(14, 9))
    image = axis.imshow(grid.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(range(len(grid.columns)), grid.columns, rotation=90)
    axis.set_yticks(range(len(grid.index)), grid.index)
    axis.set_title("Share of available days processed (blank: the source does not cover that year)")
    figure.colorbar(image, ax=axis, shrink=0.7)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_fields(path: Path) -> list[str]:
    """A map of every field, from May 2023 where the store has it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from oceandata.domain import load_domain

    domain = load_domain()
    panels = []
    for source in process.SOURCES:
        folder = process.PROCESSED / source
        years = sorted(int(p.stem) for p in folder.glob("*.zarr")) if folder.exists() else []
        if not years:
            continue
        year = 2023 if 2023 in years else years[-1]
        ds = process.open_year(source, year)
        days = ds.time.values.astype("datetime64[D]")
        wanted = np.flatnonzero((days >= np.datetime64(MONTH[0])) & (days <= np.datetime64(MONTH[1])))
        index = int(wanted[len(wanted) // 2]) if wanted.size else len(days) - 1
        for name in ds.data_vars:
            field = ds[name].isel(time=index)
            label = f"{source}.{name} {days[index]}"
            if "depth" in field.dims:
                field = field.sel(depth=100)
                label += " 100 m"
            panels.append((label, field.values))
        ds.close()
    if not panels:
        return []
    columns = 4
    rows = -(-len(panels) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(18, 2.6 * rows), squeeze=False)
    extent = (domain.lon[0], domain.lon[-1], domain.lat[0], domain.lat[-1])
    for axis in axes.flat:
        axis.axis("off")
    for axis, (label, values) in zip(axes.flat, panels):
        axis.axis("on")
        image = axis.imshow(values, origin="lower", extent=extent, cmap="viridis")
        axis.set_title(label, fontsize=9)
        axis.set_facecolor("#d9d9d9")
        figure.colorbar(image, ax=axis, shrink=0.8)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)
    return [label for label, _ in panels]


def write_report() -> Path:
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    grids = grid_coverage()
    tables = table_coverage()
    grids.to_csv(REPORTS / "coverage.csv", index=False)
    plot_heatmap(grids, figures / "coverage.png")
    plot_fields(figures / "fields.png")

    summary = grids.groupby("source", sort=False).agg(
        first_year=("year", "min"), last_year=("year", "max"), days=("days", "sum"),
        expected=("expected_days", "sum"), sea_filled=("sea_filled", "mean"))
    summary["percent"] = (100 * summary.days / summary.expected).round(1)
    lines = ["# Data coverage", "", f"Written {date.today() - timedelta(0)} by `scripts/report_data.py`.", "",
             "![coverage](figures/coverage.png)", "", "![fields](figures/fields.png)", "",
             "## Gridded sources", "",
             "| Source | Years | Days processed | Days available | Percent | Sea cells filled |",
             "|---|---|---|---|---|---|"]
    for source, row in summary.iterrows():
        filled = "" if np.isnan(row.sea_filled) else f"{100 * row.sea_filled:.0f}%"
        lines.append(f"| {source} | {row.first_year}-{row.last_year} | {int(row.days)} | {int(row.expected)} "
                     f"| {row.percent} | {filled} |")
    lines += ["", "## Profile and surface tables", ""]
    if len(tables):
        totals = tables.groupby("table").agg(first=("year", "min"), last=("year", "max"), rows=("rows", "sum"))
        lines += ["| Table | Years | Rows |", "|---|---|---|"]
        lines += [f"| {name} | {r['first']}-{r['last']} | {r['rows']:,} |" for name, r in totals.iterrows()]
        tables.to_csv(REPORTS / "coverage_tables.csv", index=False)
    else:
        lines.append("Not built yet: `python scripts/process.py --profiles`.")
    lines += ["", "## Other files", "", *small_files(), ""]
    path = REPORTS / "coverage.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
