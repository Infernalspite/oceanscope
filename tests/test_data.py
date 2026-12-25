"""Checks on the processed data. Skipped until there is something to check."""

from functools import cache

import numpy as np
import pytest

from oceandata import process, profiles
from oceandata.domain import load_domain
from oceandata.masks import inside_north_indian

# plausible limits of each variable, in its own unit
LIMITS = {
    "thetao": (0, 40), "to": (0, 40), "sst": (8, 40), "so": (0, 45), "sss": (0, 45), "zos": (-2, 3),
    "sla": (-2, 2), "adt": (-2, 3), "u": (-4, 4), "v": (-4, 4), "uo": (-4, 4), "vo": (-4, 4),
    "u10": (-60, 60), "v10": (-60, 60), "wspd": (0, 80), "curl": (-3e-5, 3e-5), "logchl": (-3, 2.5),
    "mlotst": (0, 1000), "o2": (-5, 500), "no3": (-0.5, 60), "chl": (-0.01, 100), "sst_std": (0, 8),
}


@cache
def stores() -> list:
    return sorted((source, int(path.stem)) for source in process.SOURCES
                  for path in (process.PROCESSED / source).glob("*.zarr"))


def latest_of_each_source() -> list:
    return list({source: (source, year) for source, year in stores()}.values())


pytestmark = pytest.mark.skipif(not stores(), reason="no processed data yet")


@pytest.mark.parametrize("source, year", latest_of_each_source())
def test_store_is_on_the_project_grid_and_plausible(source, year):
    domain = load_domain()
    with process.open_year(source, year) as ds:
        assert np.allclose(ds.lat, domain.lat) and np.allclose(ds.lon, domain.lon)
        days = ds.time.values.astype("datetime64[D]")
        assert (np.diff(days).astype(int) > 0).all(), "days must be unique and in order"
        assert {int(str(d)[:4]) for d in days} == {year}
        outside = ~inside_north_indian()
        step = max(len(days) // 12, 1)
        for name in ds.data_vars:
            values = ds[name].isel(time=slice(0, None, step)).values
            assert np.isfinite(values).any(), f"{name} is empty"
            assert np.isnan(values[..., outside]).all(), f"{name} has values outside the project waters"
            if name in LIMITS:
                low, high = LIMITS[name]
                assert low <= np.nanmin(values) and np.nanmax(values) <= high, name


def test_argo_table_is_plausible():
    table = profiles.load_profiles(("argo",))
    if table.empty:
        pytest.skip("profile tables not built")
    temperature = profiles.temperatures(table)
    assert table.region.ne("pacific").all()
    assert table.lat.between(0, 32).all() and table.lon.between(40, 110).all()
    assert np.nanmin(temperature) > 1 and np.nanmax(temperature) < 37
    assert table.time.min().year >= 1999
    assert not table.duplicated(["platform", "cycle", "time"]).any()
