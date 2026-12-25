"""Do not call something an event where the estimate cannot support it.

A flag stands only if the surface there was observed that day and the departure from normal is
larger than the uncertainty of the estimate. The rest is reported as unconfirmed or unobserved.
"""

import numpy as np

from aquadepth import data
from oceananomaly.detectors import upper_levels

NORMAL, EVENT, UNCERTAIN, UNOBSERVED = 0, 1, 2, 3
STATUS = ("normal", "event", "within the uncertainty", "poorly observed")
KEY_CHANNELS = ("sst", "sla", "wind_u", "cur_u")  # what the estimate mostly rests on
ENOUGH = 0.5  # share of the key channels that must be present at a cell


def observed_share(cubes: data.Cubes, day) -> np.ndarray:
    """(lat, lon) share of the key surface channels that have a value at each cell that day."""
    year, position = cubes._locate(day)
    names = data.channel_names()
    wanted = [names.index(n) for n in KEY_CHANNELS if n in names]
    masks = np.asarray(cubes.masks_of[year][position][wanted], "float32")
    return masks.mean(axis=0)


def gate(flag: np.ndarray, anomaly: np.ndarray, observed: np.ndarray,
         half_width: np.ndarray | None = None) -> np.ndarray:
    """(lat, lon) status of every cell.

    `flag` (lat, lon) from a detector, `anomaly` and `half_width` (depth, lat, lon): half the width of
    the calibrated interval, or None when no uncertainty has been calibrated.
    """
    significant = np.ones(flag.shape, bool)
    if half_width is not None:
        levels = upper_levels()
        with np.errstate(invalid="ignore"):
            significant = (np.abs(anomaly[levels]) > half_width[levels]).any(axis=0)
    status = np.full(flag.shape, NORMAL, "int8")
    status[flag & ~significant] = UNCERTAIN
    status[flag & significant] = EVENT
    status[flag & (observed < ENOUGH)] = UNOBSERVED
    return status
