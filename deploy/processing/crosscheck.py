"""Regrid the sample files to 0.25 degrees with xESMF and with CDO (runs inside the container).

Results go to data/crosscheck/, where `scripts/crosscheck.py` compares them with the project's own
regridding.
"""

import subprocess
from pathlib import Path

import numpy as np
import xarray as xr
import xesmf as xe

SAMPLES = Path("/work/data/samples")
OUT = Path("/work/data/crosscheck")
# the block the sample files cover
LAT, LON = (10.0, 12.0), (60.0, 62.0)
STEP = 0.25


def sample_fields() -> dict[str, xr.DataArray]:
    """name -> 2D field with `lat`, `lon` coordinates."""
    with xr.open_dataset(SAMPLES / "glorys" / "glorys.nc") as ds:
        surface = ds["thetao"].isel(time=0, depth=0).load()
        deep = ds["thetao"].isel(time=0).sel(depth=100, method="nearest").load()
    with xr.open_dataset(SAMPLES / "ostia" / "ostia.nc") as ds:
        sst = ds["analysed_sst"].isel(time=0).load()
    fields = {"glorys_surface": surface, "glorys_100m": deep, "ostia_sst": sst}
    return {k: v.rename(latitude="lat", longitude="lon").drop_vars("depth", errors="ignore")
            for k, v in fields.items()}


def bounds(centres: np.ndarray) -> np.ndarray:
    step = np.median(np.diff(centres))
    return np.append(centres - step / 2, centres[-1] + step / 2)


def target_axes():
    lat = np.arange(LAT[0] + STEP / 2, LAT[1], STEP)
    lon = np.arange(LON[0] + STEP / 2, LON[1], STEP)
    return lat, lon


def with_xesmf(field: xr.DataArray) -> np.ndarray:
    lat, lon = target_axes()
    source = xr.Dataset(coords={"lat": field.lat.values, "lon": field.lon.values,
                                "lat_b": bounds(field.lat.values), "lon_b": bounds(field.lon.values)})
    target = xr.Dataset(coords={"lat": lat, "lon": lon, "lat_b": bounds(lat), "lon_b": bounds(lon)})
    regridder = xe.Regridder(source, target, "conservative")
    values = field.values.astype("float64")
    valid = np.isfinite(values)
    total = regridder(np.where(valid, values, 0.0))
    area = regridder(valid.astype("float64"))
    return np.where(area > 0.5, total / np.maximum(area, 1e-12), np.nan)


def with_cdo(name: str, field: xr.DataArray) -> np.ndarray:
    lat, lon = target_axes()
    source = OUT / f"{name}_in.nc"
    field.to_dataset(name="value").to_netcdf(source, encoding={"value": {"dtype": "float64"}})
    grid = OUT / "grid.txt"
    grid.write_text(
        f"gridtype = lonlat\nxsize = {lon.size}\nysize = {lat.size}\n"
        f"xfirst = {lon[0]}\nxinc = {STEP}\nyfirst = {lat[0]}\nyinc = {STEP}\n"
    )
    result = OUT / f"{name}_cdo.nc"
    subprocess.run(["cdo", "-s", "-O", f"remapcon,{grid}", str(source), str(result)], check=True)
    with xr.open_dataset(result) as ds:
        values = ds["value"].values
    source.unlink()
    result.unlink()
    return values


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lat, lon = target_axes()
    out = xr.Dataset(coords={"lat": lat, "lon": lon})
    for name, field in sample_fields().items():
        for tool, values in (("xesmf", with_xesmf(field)), ("cdo", with_cdo(name, field))):
            out[f"{name}_{tool}"] = (("lat", "lon"), values)
    out.to_netcdf(OUT / "regridded.nc")
    print("wrote", OUT / "regridded.nc")


if __name__ == "__main__":
    main()
