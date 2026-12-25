"""ONI and IOD (DMI) as daily series, and the depth of the sea floor on the project grid."""

from functools import cache

import numpy as np
import pandas as pd

from oceandata import regrid
from oceandata.runner import DATA

_SEASONS = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")


@cache
def oni() -> pd.Series:
    """Oceanic Nino Index, one value per month (the middle month of each 3-month season)."""
    table = pd.read_csv(DATA / "raw" / "oni" / "oni.ascii.txt", sep=r"\s+")
    month = table.SEAS.map({season: k + 1 for k, season in enumerate(_SEASONS)})
    times = pd.to_datetime({"year": table.YR, "month": month, "day": 15})
    return pd.Series(table.ANOM.to_numpy(float), index=times).sort_index()


@cache
def dmi() -> pd.Series:
    """Dipole Mode Index, monthly. Missing months are marked -9999 in the file."""
    values, times = [], []
    lines = (DATA / "raw" / "dmi" / "dmi.had.long.data").read_text().splitlines()
    first, last = (int(v) for v in lines[0].split()[:2])
    for line in lines[1:]:
        parts = line.split()
        if len(parts) != 13 or not parts[0].isdigit() or not first <= int(parts[0]) <= last:
            continue
        for month, text in enumerate(parts[1:], 1):
            if float(text) > -999:
                times.append(pd.Timestamp(int(parts[0]), month, 15))
                values.append(float(text))
    return pd.Series(values, index=pd.DatetimeIndex(times)).sort_index()


def daily(series: pd.Series, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values on the given days, interpolated between months.

    Returns (values, known). After the last month the last value is repeated and marked unknown.
    """
    days = np.asarray(days, "datetime64[ns]").astype("int64")
    times = series.index.to_numpy("datetime64[ns]").astype("int64")
    values = np.interp(days, times, series.to_numpy(float))
    month = 31 * 86_400 * 1_000_000_000
    known = (days >= times[0] - month) & (days <= times[-1] + month)
    return values.astype("float32"), known


@cache
def bathymetry() -> np.ndarray:
    """Mean depth of the sea floor (m, positive down) in each project cell; 0 where there is no sea."""
    import netCDF4

    with netCDF4.Dataset(DATA / "raw" / "bathymetry" / "etopo2022_1arcmin.nc") as handle:
        lat = np.asarray(handle["latitude"][:], "float64")
        lon = np.asarray(handle["longitude"][:], "float64")
        height = np.ma.filled(handle["z"][:], np.nan).astype("float64")
    below = np.where(height < 0, -height, np.nan)
    depth = regrid.area_mean(below, lat, lon, min_fraction=0.0, lattice=None)
    return np.nan_to_num(depth).astype("float32")
