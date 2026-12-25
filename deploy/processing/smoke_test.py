"""Regrid a small constant-plus-gradient field with both xESMF and CDO."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import xesmf as xe


def main() -> None:
    lat = 5.0625 + 0.125 * np.arange(16)
    lon = 45.0625 + 0.125 * np.arange(16)
    field = 25.0 + 0.1 * (lat[:, None] - 6.0) + 0.0 * lon[None, :]
    src = xr.Dataset(
        {"sst": (("lat", "lon"), field)},
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
    )

    # xESMF conservative regridding needs cell bounds
    source = xe.util.grid_2d(45.0, 47.0, 0.125, 5.0, 7.0, 0.125)
    target = xe.util.grid_2d(45.0, 47.0, 0.25, 5.0, 7.0, 0.25)
    out = xe.Regridder(source, target, "conservative")(field)
    assert out.shape == (8, 8), out.shape
    assert abs(float(out.mean()) - field.mean()) < 1e-3

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src.to_netcdf(tmp / "in.nc")
        (tmp / "grid.txt").write_text(
            "gridtype = lonlat\nxsize = 8\nysize = 8\n"
            "xfirst = 45.125\nxinc = 0.25\nyfirst = 5.125\nyinc = 0.25\n"
        )
        subprocess.run(
            ["cdo", "-s", f"remapcon,{tmp / 'grid.txt'}", str(tmp / "in.nc"), str(tmp / "out.nc")],
            check=True,
        )
        with xr.open_dataset(tmp / "out.nc") as ds:
            assert ds.sst.shape == (8, 8), ds.sst.shape
            assert abs(float(ds.sst.mean()) - field.mean()) < 1e-3

    print("processing container OK: xESMF", xe.__version__, "and CDO regrid agree")


if __name__ == "__main__":
    main()
