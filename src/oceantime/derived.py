"""Quantities derived from a column of temperature (and salinity) on the project depths.

Every function takes (depth, ...) arrays and returns an array of the remaining shape, NaN where the
column does not hold the answer. The project levels are coarse near the surface, so layer depths are
interpolated between levels and should be read to about 5 m.
"""

import gsw
import numpy as np

from oceandata.domain import load_domain

RHO, CP = 1025.0, 3993.0  # sea water: kg/m3 and J/(kg K)


def _depths(temperature: np.ndarray) -> np.ndarray:
    return np.asarray(load_domain().depths_m, "float64")[: len(temperature)]


def crossing_depth(profile: np.ndarray, threshold, depths: np.ndarray, start: int = 0) -> np.ndarray:
    """Depth where `profile` first falls to `threshold`, looking down from level `start`."""
    out = np.full(profile.shape[1:], np.nan)
    threshold = np.broadcast_to(threshold, out.shape)
    found = ~(profile[start] > threshold)  # a column that starts at or below the threshold has no crossing
    for k in range(start, len(depths) - 1):
        upper, lower = profile[k], profile[k + 1]
        here = ~found & (lower <= threshold) & (upper > threshold)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = (upper - threshold) / (upper - lower)
        out = np.where(here, depths[k] + share * (depths[k + 1] - depths[k]), out)
        found |= here | ~np.isfinite(lower)
    return out


def isotherm_depth(temperature: np.ndarray, value: float) -> np.ndarray:
    """Depth of one isotherm: D20 and D26 are the usual two."""
    return crossing_depth(temperature, value, _depths(temperature))


def _integral(values: np.ndarray, depths: np.ndarray, bottom) -> np.ndarray:
    """Trapezoidal integral from the surface to `bottom` (metres, scalar or map)."""
    total = np.zeros(values.shape[1:])
    bottom = np.broadcast_to(bottom, total.shape)
    for k in range(len(depths) - 1):
        top, base = depths[k], depths[k + 1]
        part = np.clip(bottom - top, 0, base - top)
        share = part / (base - top)
        used = part > 0
        with np.errstate(invalid="ignore"):
            end = values[k] + share * (values[k + 1] - values[k])
            total = total + np.where(used, 0.5 * (values[k] + end) * part, 0.0)
    return total


def heat_content(temperature: np.ndarray, bottom: float = 300.0, reference: float = 0.0) -> np.ndarray:
    """Heat of the water from the surface to `bottom`, in J/m2, above `reference` degrees C."""
    depths = _depths(temperature)
    out = RHO * CP * _integral(temperature - reference, depths, bottom)
    deepest = depths[np.searchsorted(depths, bottom)]
    return np.where(np.isfinite(temperature[list(depths).index(deepest)]), out, np.nan)


def cyclone_heat_potential(temperature: np.ndarray) -> np.ndarray:
    """Heat above 26 degrees C from the surface to D26, in kJ/cm2. Zero where the surface is colder."""
    depths = _depths(temperature)
    bottom = isotherm_depth(temperature, 26.0)
    out = RHO * CP * _integral(temperature - 26.0, depths, np.nan_to_num(bottom)) / 1e7
    out = np.where(np.isfinite(bottom), out, np.nan)
    return np.where(temperature[0] <= 26.0, 0.0, out)


def isothermal_layer_depth(temperature: np.ndarray, drop: float = 0.2) -> np.ndarray:
    """Depth at which temperature is `drop` degrees below its value at 10 m."""
    depths = _depths(temperature)
    ten = list(depths).index(10.0)
    return crossing_depth(temperature, temperature[ten] - drop, depths, start=ten)


def potential_density(temperature: np.ndarray, salinity: np.ndarray, lat, lon) -> np.ndarray:
    """Sigma-0 from potential temperature and practical salinity.

    `lat` and `lon` broadcast to the shape of one level: maps for a field, one value per profile.
    """
    depths = _depths(temperature).reshape(-1, *[1] * (temperature.ndim - 1))
    lat = np.broadcast_to(lat, temperature.shape[1:])
    lon = np.broadcast_to(lon, temperature.shape[1:])
    pressure = gsw.p_from_z(-depths, lat[None])
    absolute = gsw.SA_from_SP(salinity, pressure, lon[None], lat[None])
    return gsw.sigma0(absolute, gsw.CT_from_pt(absolute, temperature))


def mixed_layer_depth(temperature: np.ndarray, salinity: np.ndarray, lat, lon, step: float = 0.03) -> np.ndarray:
    """Depth at which density is `step` kg/m3 above its value at 10 m (de Boyer Montegut)."""
    depths = _depths(temperature)
    ten = list(depths).index(10.0)
    density = potential_density(temperature, salinity, lat, lon)
    return crossing_depth(-density, -(density[ten] + step), depths, start=ten)


def thermocline_depth(temperature: np.ndarray) -> np.ndarray:
    """Middle of the layer pair with the strongest cooling with depth, between 20 and 300 m."""
    depths = _depths(temperature)
    with np.errstate(invalid="ignore"):
        cooling = -(temperature[1:] - temperature[:-1]) / np.diff(depths).reshape(-1, *[1] * (temperature.ndim - 1))
    middle = 0.5 * (depths[1:] + depths[:-1])
    usable = (middle >= 20) & (middle <= 300)
    cooling = np.where(usable.reshape(-1, *[1] * (temperature.ndim - 1)) & np.isfinite(cooling), cooling, -np.inf)
    best = np.argmax(cooling, axis=0)
    return np.where(np.isfinite(np.max(cooling, axis=0)), middle[best], np.nan)
