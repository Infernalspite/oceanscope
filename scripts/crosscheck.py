"""Compare the project's regridding with xESMF and CDO on the sample files.

  python scripts/crosscheck.py      needs Docker and the samples from scripts/fetch_samples.py
"""

import subprocess
import sys

import numpy as np
import xarray as xr

from oceandata import regrid
from oceandata.runner import DATA, ROOT

COMPOSE = ["docker", "compose", "--env-file", ".env", "-f", "deploy/docker-compose.yml"]
LIMIT = 0.02  # degrees C


def own(path, variable: str, level=None) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        field = ds[variable].isel(time=0)
        if level is not None:
            field = field.sel(depth=level, method="nearest") if level else field.isel(depth=0)
        lat, lon = field.latitude.values, field.longitude.values
        mean = regrid.area_mean(field.values.astype("float64"), lat, lon)
    lat_edges, lon_edges = regrid.target_edges()
    centres = ((lat_edges[:-1] + lat_edges[1:]) / 2, (lon_edges[:-1] + lon_edges[1:]) / 2)
    return xr.DataArray(mean, coords={"lat": centres[0], "lon": centres[1]}, dims=("lat", "lon"))


def main() -> int:
    subprocess.run(COMPOSE + ["run", "--rm", "processing", "python", "processing/crosscheck.py"],
                   cwd=ROOT, check=True)
    samples = DATA / "samples"
    mine = {
        "glorys_surface": own(samples / "glorys" / "glorys.nc", "thetao", 0),
        "glorys_100m": own(samples / "glorys" / "glorys.nc", "thetao", 100),
        "ostia_sst": own(samples / "ostia" / "ostia.nc", "analysed_sst"),
    }
    lines = ["# Regridding cross-check", "",
             "Area-weighted means on the 0.25 degree grid from the project code, against xESMF",
             "(conservative) and CDO (remapcon) on the same sample files. Cells on the edge of a",
             "sample block are left out.", "",
             "| Field | Tool | Cells | Mean difference | Largest difference |", "|---|---|---|---|---|"]
    worst = 0.0
    with xr.open_dataset(DATA / "crosscheck" / "regridded.nc") as other:
        inner = other.isel(lat=slice(1, -1), lon=slice(1, -1))
        for name, field in mine.items():
            matched = field.sel(lat=inner.lat, lon=inner.lon, method="nearest")
            for tool in ("xesmf", "cdo"):
                difference = np.abs(matched.values - inner[f"{name}_{tool}"].values)
                good = np.isfinite(difference)
                worst = max(worst, float(difference[good].max()))
                lines.append(f"| {name} | {tool} | {int(good.sum())} | {difference[good].mean():.5f} "
                             f"| {difference[good].max():.5f} |")
    verdict = "agree" if worst <= LIMIT else "DISAGREE"
    lines += ["", f"Largest difference {worst:.5f} °C (limit {LIMIT}): the three methods {verdict}.", ""]
    report = ROOT / "reports" / "regrid_crosscheck.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if worst <= LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
