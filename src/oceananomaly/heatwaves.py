"""Marine heatwaves after Hobday et al. (2016, 2018), at the surface and at any depth.

A heatwave is at least five days above the day's 90th percentile; events separated by two days or
less are one. Its category counts how many times the threshold's distance above normal is reached.
"""

import numpy as np

MIN_DAYS, MAX_GAP = 5, 2
CATEGORIES = ("none", "moderate", "strong", "severe", "extreme")


def run_lengths(x: np.ndarray) -> np.ndarray:
    """For every True element, the length of the unbroken run (along axis 0) that holds it."""
    forward = np.zeros(x.shape, "int32")
    backward = np.zeros(x.shape, "int32")
    running = np.zeros(x.shape[1:], "int32")
    for t in range(len(x)):
        running = np.where(x[t], running + 1, 0)
        forward[t] = running
    running = np.zeros(x.shape[1:], "int32")
    for t in range(len(x) - 1, -1, -1):
        running = np.where(x[t], running + 1, 0)
        backward[t] = running
    return np.where(x, forward + backward - 1, 0)


def events(exceed: np.ndarray, min_days: int = MIN_DAYS, max_gap: int = MAX_GAP) -> np.ndarray:
    """True on the days (axis 0) that belong to a heatwave."""
    long = exceed & (run_lengths(exceed) >= min_days)
    gap = ~long
    before = np.maximum.accumulate(long, axis=0)
    after = np.maximum.accumulate(long[::-1], axis=0)[::-1]
    return long | (gap & (run_lengths(gap) <= max_gap) & before & after)


def intensity(anomaly: np.ndarray, mean: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Departure from normal in units of the threshold's departure: above 1 is above the threshold."""
    return (anomaly - mean) / np.maximum(threshold - mean, 0.05)


def category(anomaly: np.ndarray, mean: np.ndarray, threshold: np.ndarray, event: np.ndarray) -> np.ndarray:
    """0 outside an event, then 1 moderate, 2 strong, 3 severe, 4 extreme."""
    level = np.clip(np.floor(np.nan_to_num(intensity(anomaly, mean, threshold))), 1, 4)
    return np.where(event, level, 0).astype("int8")


def describe(days: np.ndarray, anomaly: np.ndarray, mean: np.ndarray, threshold: np.ndarray) -> list[dict]:
    """The events of one point's series, for reports and the timeline."""
    inside = events(anomaly > threshold)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
    out = []
    for first, last in zip(edges[::2], edges[1::2]):
        part = slice(first, last)
        above = anomaly[part] - mean[part]
        peak = float(np.nanmax(intensity(anomaly[part], mean[part], threshold[part])))
        out.append({"start": str(days[first]), "end": str(days[last - 1]), "days": int(last - first),
                    "max_intensity_c": float(np.nanmax(above)), "mean_intensity_c": float(np.nanmean(above)),
                    "cumulative_c_days": float(np.nansum(above)),
                    "category": CATEGORIES[int(np.clip(np.floor(peak), 1, 4))]})
    return out
