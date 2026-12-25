from datetime import date, timedelta
from itertools import pairwise

import numpy as np

from modelmatch.splits import load_splits
from oceandata.domain import load_domain


def test_grid_matches_specification():
    d = load_domain()
    assert (d.lat.size, d.lon.size) == (100, 240)
    assert (d.lat[0], d.lat[-1]) == (5.125, 29.875)
    assert (d.lon[0], d.lon[-1]) == (45.125, 104.875)
    assert np.allclose(np.diff(d.lat), 0.25)


def test_fifteen_increasing_depths():
    depths = load_domain().depths_m
    assert len(depths) == 15
    assert depths[0] == 0 and depths[-1] == 1000
    assert all(a < b for a, b in pairwise(depths))


def test_splits_are_ordered_and_do_not_overlap():
    splits = load_splits()
    order = ["train", "validation", "calibration", "test", "sealed"]
    for earlier, later in pairwise(order):
        assert splits[earlier][0] < splits[earlier][1] < splits[later][0]


def test_guard_gap_is_applied():
    splits = load_splits()
    for name in ("validation", "calibration", "test"):
        start = splits[name][0]
        assert start == date(start.year, 1, 1) + timedelta(days=30)
