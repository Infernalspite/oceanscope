"""Every derived product of one day, as maps."""

import numpy as np

from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceantime import derived

PRODUCTS = {
    "d20": ("Depth of the 20 °C isotherm", "m"),
    "d26": ("Depth of the 26 °C isotherm", "m"),
    "tchp": ("Tropical cyclone heat potential", "kJ/cm²"),
    "ohc300": ("Heat content, 0-300 m", "GJ/m²"),
    "ohc700": ("Heat content, 0-700 m", "GJ/m²"),
    "ild": ("Isothermal layer depth", "m"),
    "mld": ("Mixed layer depth", "m"),
    "thermocline": ("Thermocline depth", "m"),
}
RECIPES = {
    "d20": lambda t: derived.isotherm_depth(t, 20.0),
    "d26": lambda t: derived.isotherm_depth(t, 26.0),
    "tchp": derived.cyclone_heat_potential,
    "ohc300": lambda t: derived.heat_content(t, 300.0) / 1e9,
    "ohc700": lambda t: derived.heat_content(t, 700.0) / 1e9,
    "ild": derived.isothermal_layer_depth,
    "thermocline": derived.thermocline_depth,
}


def compute(temperature: np.ndarray, salinity: np.ndarray | None = None, names=None) -> dict[str, np.ndarray]:
    """{name: (lat, lon)}. Mixed layer depth needs salinity and is left out without it."""
    domain = load_domain()
    sea = seafloor_mask()[0]
    wanted = list(names or PRODUCTS)
    out = {}
    for name in wanted:
        if name == "mld":
            if salinity is None:
                continue
            values = derived.mixed_layer_depth(temperature, salinity, domain.lat[:, None], domain.lon[None, :])
        else:
            values = RECIPES[name](temperature)
        out[name] = np.where(sea, values, np.nan).astype("float32")
    return out
