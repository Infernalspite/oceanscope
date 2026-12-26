import re
from datetime import date
from urllib.parse import unquote

import netCDF4
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from oceandata import masks, open_sources, process, profiles, regrid
from oceandata.domain import load_domain


def write_tile(path, lat, lon, value, area):
    time = np.array(["2021-01-01", "2021-01-02"], dtype="datetime64[ns]")
    xr.Dataset(
        {"thetao": (("time", "lat", "lon"), np.full((2, len(lat), len(lon)), value, "float32")),
         "area": (("lat", "lon"), np.full((len(lat), len(lon)), area))},
        coords={"time": time, "lat": lat, "lon": lon},
    ).to_netcdf(path)


def test_tiles_sharing_a_cell_are_weighted_by_their_area(tmp_path):
    domain = load_domain()
    lat_edges, lon_edges = regrid.target_edges()
    full = regrid.cell_area(lat_edges, lon_edges)[0, 0]
    write_tile(tmp_path / "a.nc", domain.lat[:1], domain.lon[:1], 20.0, 0.75 * full)
    write_tile(tmp_path / "b.nc", domain.lat[:1], domain.lon[:1], 24.0, 0.25 * full)
    out = process.combine_tiles([tmp_path / "a.nc", tmp_path / "b.nc"], 2021, ["thetao"])
    assert out.sizes["time"] == 2
    assert np.isclose(out.thetao.values[0, 0, 0], 21.0)
    assert np.isnan(out.thetao.values[0, 1, 1])


def test_curl_of_an_eastward_increasing_northward_stress():
    domain = load_domain()
    lam = np.radians(domain.lon)
    tauy = np.tile(0.1 * lam, (domain.lat.size, 1))
    curl = process.curl_of_stress(np.zeros_like(tauy), tauy)
    expected = 0.1 / (process.EARTH_RADIUS * np.cos(np.radians(domain.lat)))
    assert np.allclose(curl, expected[:, None], rtol=1e-4)


def test_cell_statistics_of_a_uniform_field():
    lat = np.round(5.0 + 0.05 * np.arange(20) + 0.025, 4)
    lon = np.round(45.0 + 0.05 * np.arange(20) + 0.025, 4)
    stats = regrid.cell_statistics(np.full((20, 20), 27.0), lat, lon)
    assert np.allclose(stats["mean"][:4, :4], 27.0)
    assert np.allclose(stats["std"][:4, :4], 0.0, atol=1e-4)
    assert np.allclose(stats["water"][:4, :4], 1.0, atol=1e-5)
    assert np.isnan(stats["mean"][10, 10])


def test_levels_are_not_bridged_over_wide_gaps():
    out = profiles.to_levels([5, 100, 130], [28, 20, 18], targets=(0, 5, 30, 100, 125, 150))
    assert out[0] == 28 and out[1] == 28
    assert np.isnan(out[2])  # 95 m between the observations
    assert out[3] == 20
    assert np.isclose(out[4], 18.333333)
    assert np.isnan(out[5])  # below the deepest observation


def test_a_shallow_target_needs_an_observation_near_the_surface():
    assert np.isnan(profiles.to_levels([30, 40], [27, 26], targets=(0,))[0])
    assert np.isclose(profiles.to_levels([500, 992], [11, 7], targets=(1000,))[0], 7)


def test_profile_rows_are_checked():
    pressure = np.arange(5.0, 515, 10)  # the last sample lies just below 500 m
    warm = np.linspace(29, 11, pressure.size)
    salt = np.full(pressure.size, 36.0)
    row = profiles.record("argo", "1", 1, "2021-03-01", 15.0, 65.0, "D", pressure, warm, salt)
    assert row["region"] == "arabian_sea"
    assert 10.5 < row["t500"] < 12
    assert row["t500"] < np.interp(500, pressure, warm)  # potential temperature is lower at depth
    stuck = profiles.record("argo", "1", 2, "2021-03-02", 15.0, 65.0, "A", pressure,
                            np.full(pressure.size, 28.8), salt)
    assert stuck is None
    pacific = profiles.record("argo", "1", 3, "2021-03-02", 10.0, 102.0, "D", pressure, warm, salt)
    assert pacific is None


def test_a_ship_file_read_in_pieces_gives_the_same_profiles(monkeypatch, tmp_path):
    temperature = 28.0 - 0.5 * np.arange(6)[:, None] - np.arange(4)[None, :]
    xr.Dataset(
        {"TEMP": (("TIME", "DEPTH"), temperature), "TEMP_QC": (("TIME", "DEPTH"), np.ones((6, 4))),
         "DEPH": (("TIME", "DEPTH"), np.tile([2.0, 10.0, 20.0, 30.0], (6, 1))),
         "LATITUDE": ("TIME", [15.0, 15.0, 50.0, 15.0, 15.0, 15.0]),  # the third cast is elsewhere
         "LONGITUDE": ("TIME", np.full(6, 65.0))},
        coords={"TIME": pd.date_range("2021-03-01", periods=6)},
    ).to_netcdf(tmp_path / "ship.nc", encoding={"TEMP": {"chunksizes": (2, 4)}})

    whole = pd.DataFrame(profiles.insitu_file(tmp_path / "ship.nc", "XB"))
    monkeypatch.setattr(profiles, "BLOCK", 2)
    pieces = pd.DataFrame(profiles.insitu_file(tmp_path / "ship.nc", "XB"))

    assert pieces.equals(whole)
    assert pieces["cycle"].tolist() == [0, 1, 2, 3, 4]
    assert np.allclose(pieces["t0"], [28.0, 27.5, 26.5, 26.0, 25.5], atol=0.01)


def test_a_mooring_that_lists_its_depths_once_gives_a_row_a_day(tmp_path):
    warm = np.repeat([[28.0, 27.0], [26.0, 25.0]], 24, axis=0)  # two days of hourly records
    xr.Dataset(
        {"TEMP": (("TIME", "DEPTH"), warm), "DEPH": ("DEPTH", [1.0, 10.0]),
         "LATITUDE": ((), 15.0), "LONGITUDE": ((), 65.0)},
        coords={"TIME": pd.date_range("2021-03-01", periods=48, freq="h")},
    ).to_netcdf(tmp_path / "mooring.nc")

    rows = profiles.insitu_file(tmp_path / "mooring.nc", "MO")

    assert [str(row["time"].date()) for row in rows] == ["2021-03-01", "2021-03-02"]
    assert np.allclose([row["t0"] for row in rows], [28.0, 26.0], atol=0.01)
    assert np.allclose([row["t10"] for row in rows], [27.0, 25.0], atol=0.01)


def test_surface_readings_that_cannot_be_right_are_dropped(tmp_path):
    xr.Dataset(
        {"TEMP": (("TIME", "DEPTH"), [[29.0], [-2.0], [38.8], [np.nan]]),
         "PSAL": (("TIME", "DEPTH"), [[35.0], [36.0], [0.0], [np.nan]]),
         "LATITUDE": ("TIME", [10.0, 11.0, 12.0, 13.0]), "LONGITUDE": ("TIME", np.full(4, 65.0))},
        coords={"TIME": pd.date_range("2021-03-01", periods=4)},
    ).to_netcdf(tmp_path / "intake.nc")

    table = profiles.surface_file(tmp_path / "intake.nc", "TS")

    assert table.lat.tolist() == [10.0, 11.0]  # nothing usable in the third and fourth records
    assert table.sss.tolist() == [35.0, 36.0]
    assert table.sst.iloc[0] == 29.0 and np.isnan(table.sst.iloc[1])


def test_the_depths_are_read_once():
    assert profiles.depths() is profiles.depths()


def test_impossible_values_are_dropped():
    keep = profiles.plausible(np.array([10.0, 700.0, 700.0]), np.array([29.0, 28.0, 10.0]))
    assert keep.tolist() == [True, False, True]


def test_scoring_floats_are_a_fixed_part_of_all_floats():
    names = [str(2900000 + k) for k in range(1000)]
    share = np.mean([profiles.scoring_float(n) for n in names])
    assert 0.15 < share < 0.25
    assert profiles.scoring_float("2902277") == profiles.scoring_float("2902277")


def test_loading_prefers_argo_over_the_incois_copy(tmp_path):
    base = {"platform": "1", "cycle": 1, "lat": 10.0, "lon": 70.0}
    pd.DataFrame([{**base, "source": "argo", "time": pd.Timestamp("2021-01-01 00:00:10")}]).to_parquet(
        tmp_path / "argo.parquet")
    pd.DataFrame([{**base, "source": "incois_floats", "time": pd.Timestamp("2021-01-01")}]).to_parquet(
        tmp_path / "incois_floats.parquet")
    table = profiles.load_profiles(("argo", "incois_floats"), folder=tmp_path)
    assert table.source.tolist() == ["argo"]


def test_regions():
    name = lambda lat, lon: masks.REGIONS[int(masks.region_of(lat, lon))]
    assert name(19, 70) == "arabian_sea"
    assert name(15, 88) == "bay_of_bengal"
    assert name(10, 96) == "andaman_sea"
    assert name(27, 51) == "persian_gulf"
    assert name(10, 101) == "pacific"
    assert name(6, 100) == "andaman_sea"  # Strait of Malacca


def test_months_and_area_floats():
    spans = open_sources.months(date(2010, 6, 1), date(2010, 8, 15))
    assert spans[0] == (date(2010, 6, 1), date(2010, 6, 30))
    assert spans[-1] == (date(2010, 8, 1), date(2010, 8, 15))
    table = pd.DataFrame({"file": ["a/1/profiles/x.nc", "a/1/profiles/y.nc", "a/2/profiles/z.nc"],
                          "latitude": [10.0, -40.0, -40.0], "longitude": [70.0, 70.0, 70.0]})
    assert open_sources.floats_in_area(table) == ["a/1"]


def test_floats_of_the_evaluation_years_are_downloaded_first(monkeypatch):
    index = pd.DataFrame({"file": ["aoml/11/profiles/a.nc", "incois/22/profiles/b.nc", "incois/22/profiles/c.nc"],
                          "date": ["20150101000000", "20180101000000", "20230101000000"],
                          "latitude": [10.0, 12.0, 12.0], "longitude": [70.0, 88.0, 88.0]})
    monkeypatch.setattr(open_sources, "_argo_index", lambda *_args, **_kwargs: index)
    jobs = [job for job in open_sources.argo_jobs() if job.source == "argo"]
    assert {job.target.name: job.priority for job in jobs} == {"11_prof.nc": 2, "22_prof.nc": 1}


GRID = {"dims": ["time", "latitude"], "variables": ["CHL"]}
DAYS = [f"2012-01-0{day}T00:00:00Z" for day in range(1, 8)]


def days_asked(url):
    """Positions in DAYS of the first and last day an ERDDAP request names."""
    return tuple(DAYS.index(t) for t in re.findall(r"2012-01-0\dT00:00:00Z", unquote(url))[:2])


def write_grid(path, first, last):
    with netCDF4.Dataset(path, "w") as ds:
        ds.title = "pieces"
        ds.createDimension("time", last - first + 1)
        ds.createDimension("latitude", 3)
        ds.createVariable("time", "f8", ("time",))[:] = np.arange(first, last + 1)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = [5, 6, 7]
        chl = ds.createVariable("CHL", "f4", ("time", "latitude"), fill_value=-999.0)
        chl[:] = np.ma.masked_invalid([[day, np.nan, day + 0.5] for day in range(first, last + 1)])


def test_a_year_too_big_for_the_server_is_fetched_in_pieces_and_joined(monkeypatch, tmp_path):
    asked = []

    def save(url, path, timeout=900):  # a server that gives at most two time steps
        first, last = days_asked(url)
        asked.append(last - first + 1)
        if last - first + 1 > 2:
            response = requests.Response()
            response.status_code = 413
            raise requests.HTTPError(response=response)
        write_grid(path, first, last)

    monkeypatch.setattr(open_sources, "save", save)
    target = tmp_path / "2012.nc.part"
    open_sources.save_grid(GRID, "some_dataset", DAYS[:5], target)
    with netCDF4.Dataset(target) as joined:
        assert joined.title == "pieces" and list(joined["time"][:]) == [0, 1, 2, 3, 4]
        assert list(joined["latitude"][:]) == [5, 6, 7]
        assert joined["CHL"][:].mask[:, 1].all()
        assert np.array_equal(joined["CHL"][:, 2], np.arange(5) + 0.5)
    assert asked == [5, 2, 3, 1, 2]
    assert [p.name for p in tmp_path.iterdir()] == ["2012.nc.part"]


def test_a_dropped_connection_costs_one_piece_of_a_long_run(monkeypatch, tmp_path):
    asked, line_drops = [], [True]

    def save(url, path, timeout=900):
        first, last = days_asked(url)
        asked.append((first, last))
        if first == 6 and line_drops:  # once, half way through the last piece
            line_drops.pop()
            path.write_bytes(b"half a file")
            raise requests.ConnectionError("Read timed out")
        write_grid(path, first, last)

    monkeypatch.setattr(open_sources, "save", save)
    monkeypatch.setattr(open_sources, "STEPS_AT_ONCE", 3)
    with pytest.raises(requests.ConnectionError):
        open_sources.save_grid(GRID, "some_dataset", DAYS, tmp_path / "2012.nc.1.part")
    later = tmp_path / "2012.nc.2.part"  # a later run has another process number
    open_sources.save_grid(GRID, "some_dataset", DAYS, later)
    assert asked == [(0, 2), (3, 5), (6, 6), (6, 6)]  # the first two pieces are not asked for again
    with netCDF4.Dataset(later) as joined:
        assert list(joined["time"][:]) == list(range(7))
    assert [p.name for p in tmp_path.iterdir()] == ["2012.nc.2.part"]
