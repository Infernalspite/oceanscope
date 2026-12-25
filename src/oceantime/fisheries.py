"""Thermal indicators used in fisheries and reef research. Research indicators, not advisories."""

import numpy as np

from aquadepth import data
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask

# Temperature range often used for the habitat of adult yellowfin tuna; change it for other species.
TUNA_BAND = (18.0, 28.0)
HOTSPOT, WEEKS = 1.0, 12  # NOAA Coral Reef Watch definition of degree heating weeks


def front_strength(sst: np.ndarray) -> np.ndarray:
    """Size of the horizontal gradient of surface temperature, in degrees C per 100 km."""
    domain = load_domain()
    step = float(domain.lat[1] - domain.lat[0]) * 111.2
    east = step * np.cos(np.radians(domain.lat))[:, None]
    north = np.gradient(sst, axis=0) / step
    return (100 * np.hypot(np.gradient(sst, axis=1) / east, north)).astype("float32")


def band_thickness(temperature: np.ndarray, low: float = TUNA_BAND[0], high: float = TUNA_BAND[1],
                   deepest: float = 500.0) -> np.ndarray:
    """Metres of the upper `deepest` metres whose temperature lies in [low, high]."""
    depths = np.asarray(load_domain().depths_m, "float64")
    total = np.zeros(temperature.shape[1:])
    for k in range(len(depths) - 1):
        if depths[k + 1] > deepest:
            break
        a, b = temperature[k], temperature[k + 1]
        lower, upper = np.minimum(a, b), np.maximum(a, b)
        span = upper - lower
        inside = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(span > 1e-9, inside / span, ((a >= low) & (a <= high)).astype(float))
        total += np.nan_to_num(share) * (depths[k + 1] - depths[k])
    return np.where(np.isfinite(temperature[0]), total, np.nan).astype("float32")


def warmest_month(climatology: np.ndarray | None = None) -> np.ndarray:
    """(lat, lon) highest monthly mean of the surface climatology (the reef 'MMM')."""
    coefficients = data.statistics()["target_cycle"] if climatology is None else climatology
    days = np.arange("2001-01-01", "2002-01-01", dtype="datetime64[D]")
    surface = data.evaluate_cycle(coefficients[:, 0], days)
    months = days.astype("datetime64[M]").astype(int) % 12
    return np.stack([surface[months == m].mean(axis=0) for m in range(12)]).max(axis=0)


def degree_heating_weeks(sst: np.ndarray, warmest: np.ndarray) -> np.ndarray:
    """Heat stress built up over the last 12 weeks of daily surface temperature (day, lat, lon)."""
    recent = sst[-7 * WEEKS:]
    with np.errstate(invalid="ignore"):
        hot = recent - warmest
        total = np.where(hot >= HOTSPOT, hot, 0.0).sum(axis=0) / 7.0
    return np.where(seafloor_mask()[0] & np.isfinite(recent).any(axis=0), total, np.nan).astype("float32")


def indicators(field: np.ndarray) -> dict[str, np.ndarray]:
    """The indicators that need only one day."""
    sea = seafloor_mask()[0]
    return {"front_strength": np.where(sea, front_strength(field[0]), np.nan),
            "tuna_band_m": np.where(sea, band_thickness(field), np.nan)}
