"""Which project cells belong to which sea, and which lie outside the North Indian Ocean."""

from functools import cache

import netCDF4
import numpy as np

from oceandata import regrid
from oceandata.domain import load_domain
from oceandata.runner import DATA

# the middle of the Malay peninsula: water east of this line drains to the Pacific
_DIVIDE_LAT = (5.0, 8.0, 10.0, 14.0, 30.0)
_DIVIDE_LON = (101.5, 99.2, 99.0, 99.5, 101.0)

REGIONS = ("arabian_sea", "bay_of_bengal", "andaman_sea", "persian_gulf", "pacific")
# skill is reported for each of these; "all" is every cell of the North Indian Ocean
DEMONSTRATION = ("arabian_sea", "bay_of_bengal")


def region_of(lat, lon) -> np.ndarray:
    """Index into REGIONS for each point. It does not say whether the point is sea or land."""
    lat, lon = np.broadcast_arrays(np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64"))
    region = np.where(lon < 78.0, REGIONS.index("arabian_sea"), REGIONS.index("bay_of_bengal"))
    region = np.where((lon >= 92.8) & (lat < 17.0), REGIONS.index("andaman_sea"), region)
    region = np.where((lat >= 23.5) & (lon < 56.5), REGIONS.index("persian_gulf"), region)
    return np.where(lon > np.interp(lat, _DIVIDE_LAT, _DIVIDE_LON), REGIONS.index("pacific"), region)


def region_grid() -> np.ndarray:
    domain = load_domain()
    return region_of(domain.lat[:, None], domain.lon[None, :])


def inside_north_indian() -> np.ndarray:
    return region_grid() != REGIONS.index("pacific")


@cache
def seafloor_mask() -> np.ndarray:
    """(depth, lat, lon): where there is water at each project depth, inside the North Indian Ocean.

    From the GLORYS static mask. A cell counts as water when at least half of it is, and a depth
    between two model levels needs water at the deeper one, which is what interpolation requires.
    """
    path = DATA / "raw" / "glorys_static" / "static.nc"
    if not path.exists():
        raise FileNotFoundError("run: python scripts/download.py ascat --only glorys_static")
    with netCDF4.Dataset(path) as handle:
        levels = np.asarray(handle["depth"][:], "float64")
        lat, lon = np.asarray(handle["latitude"][:]), np.asarray(handle["longitude"][:])
        mask = np.ma.filled(handle["mask"][:], 0).astype("float32")
    domain = load_domain()
    result = np.zeros((len(domain.depths_m), domain.lat.size, domain.lon.size), bool)
    for k, depth in enumerate(domain.depths_m):
        level = min(int(np.searchsorted(levels, depth)), len(levels) - 1)
        share = regrid.area_mean(mask[level].astype("float64"), lat, lon, min_fraction=0.0)
        result[k] = np.nan_to_num(share) >= regrid.MIN_SEA_FRACTION
    return result & inside_north_indian()


def sea_mask() -> np.ndarray:
    """(lat, lon): project cells that are sea at the surface."""
    return seafloor_mask()[0]
