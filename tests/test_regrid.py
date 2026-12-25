from datetime import date
from itertools import pairwise

import numpy as np

from oceandata import regrid
from oceandata.tiles import Axis, time_blocks

STEP = 1 / 12


def source_grid(low, high):
    return np.arange(round(low / STEP), round(high / STEP) + 1) * STEP


def regrid_tiles(field_of, lat_parts, lon_parts):
    """Regrid a function of (lat, lon) from separate source tiles and combine them."""
    lat_edges, lon_edges = regrid.target_edges()
    totals = np.zeros((lat_edges.size - 1, lon_edges.size - 1))
    areas = np.zeros_like(totals)
    for lat in lat_parts:
        for lon in lon_parts:
            field = field_of(lat[:, None], lon[None, :]) * np.ones((lat.size, lon.size))
            weight_lat = regrid.overlap(lat, STEP, lat_edges, spherical=True)
            weight_lon = regrid.overlap(lon, STEP, lon_edges, spherical=False)
            mean, area = regrid.partial_mean(field, weight_lat, weight_lon)
            totals += np.nan_to_num(mean) * area
            areas += area
    return regrid.combine(totals, areas, regrid.cell_area(lat_edges, lon_edges))


def wave(lat, lon):
    return 20 + np.sin(lat) + np.cos(lon / 2)


def test_constant_field_is_preserved_on_every_cell():
    out = regrid_tiles(lambda a, o: 0 * a + 0 * o + 7.0, [source_grid(5 - STEP, 30 + STEP)], [source_grid(45 - STEP, 105 + STEP)])
    assert out.shape == (100, 240)
    assert np.allclose(out, 7.0)


def test_tiles_combine_to_the_same_result_as_one_piece():
    lat, lon = source_grid(5 - STEP, 30 + STEP), source_grid(45 - STEP, 105 + STEP)
    whole = regrid_tiles(wave, [lat], [lon])
    split = regrid_tiles(wave, np.array_split(lat, 7), np.array_split(lon, 16))
    assert np.allclose(whole, split, atol=1e-10)


def test_land_is_not_averaged_in_and_mostly_land_cells_are_missing():
    lat, lon = source_grid(5 - STEP, 30 + STEP), source_grid(45 - STEP, 105 + STEP)
    out = regrid_tiles(lambda a, o: np.where(o < 75.0, np.nan, 3.0) + 0 * a, [lat], [lon])
    lon_centres = 45.125 + 0.25 * np.arange(240)
    assert np.isnan(out[:, lon_centres < 74.9]).all()
    assert np.allclose(out[:, lon_centres > 75.2], 3.0)


def test_depth_interpolation_does_not_bridge_or_extrapolate():
    source = [0.5, 10.0, 20.0, 40.0]
    column = np.array([30.0, 28.0, 26.0, np.nan]).reshape(1, 4)
    out = regrid.to_depths(column, source, [0, 5, 10, 20, 30, 50])[0]
    assert out[0] == 30.0  # above the first level
    assert np.isclose(out[1], 30.0 - 2.0 * (5 - 0.5) / 9.5)
    assert out[2] == 28.0 and out[3] == 26.0
    assert np.isnan(out[4])  # one neighbour is below the seafloor
    assert np.isnan(out[5])  # deeper than the data


def test_downloading_only_the_needed_levels_gives_the_same_profile():
    source = [0.5, 1.5, 3, 5, 8, 10, 14, 20, 26, 30, 40, 55, 70, 80, 95, 110]
    target = [0, 5, 10, 20, 30, 50, 75, 100, 125]
    column = np.linspace(29, 12, len(source)).reshape(1, -1)
    keep = regrid.needed_levels(source, target)
    assert len(keep) < len(source)
    full = regrid.to_depths(column, source, target)
    reduced = regrid.to_depths(column[:, keep], np.asarray(source)[keep], target)
    assert np.allclose(full[:, :-1], reduced[:, :-1])
    assert np.isnan(full[0, -1]) and np.isnan(reduced[0, -1])


def test_tiles_follow_storage_blocks_and_cover_the_area():
    axis = Axis(start=-80.0, step=STEP, block=16)
    tiles = axis.tiles(5.0, 30.0, blocks_per_tile=3)
    assert tiles[0][0] <= 5.0 and tiles[-1][1] >= 30.0
    for (_, end), (start, _) in pairwise(tiles):
        assert np.isclose(start - end, STEP)  # no gap, no repeated point
        assert round((start + 80.0) / STEP) % 48 == 0


def test_time_blocks_are_clipped_to_the_period():
    blocks = time_blocks(date(1993, 1, 1), 2081, date(2010, 1, 1), date(2011, 12, 31))
    assert blocks[0][0] == date(2010, 1, 1) and blocks[-1][1] == date(2011, 12, 31)
    assert all((b - a).days < 2081 for a, b in blocks)
