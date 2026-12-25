"""The viewer's colour maps, for images the service draws. Kept equal to web/src/color.ts by a test."""

import numpy as np

PALETTES = {
    "thermal": [[4, 35, 51], [23, 51, 122], [85, 59, 157], [129, 79, 143], [175, 95, 130], [222, 112, 101],
                [249, 146, 66], [249, 196, 65], [232, 250, 91]],
    "viridis": [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
                [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]],
    "balance": [[24, 28, 67], [39, 82, 169], [69, 138, 188], [155, 188, 201], [241, 236, 235], [214, 162, 142],
                [191, 87, 64], [142, 28, 43], [60, 9, 18]],
    "haline": [[42, 24, 108], [32, 63, 161], [13, 100, 148], [34, 127, 140], [45, 154, 130], [78, 181, 110],
               [153, 201, 86], [253, 238, 153]],
    "algae": [[214, 249, 207], [152, 213, 156], [86, 178, 115], [21, 141, 94], [14, 103, 77], [20, 66, 52],
              [17, 36, 20]],
    "speed": [[255, 253, 205], [215, 207, 107], [141, 174, 48], [53, 141, 32], [11, 103, 50], [23, 66, 47],
              [23, 35, 19]],
    "gray": [[20, 20, 20], [240, 240, 240]],
    "status": [[62, 84, 106], [230, 60, 50], [240, 200, 60], [140, 140, 140]],
    "heat": [[62, 84, 106], [255, 204, 0], [255, 105, 0], [200, 0, 0], [90, 0, 0]],
}
SIGNED = ("anomaly", "sea_level", "u", "v", "wind_u", "wind_v")


CLASSES = {"events": ("status", 3), "heatwave": ("heat", 4)}  # layers of classes: palette, highest code


def default_palette(variable: str) -> str:
    if variable in CLASSES:
        return CLASSES[variable][0]
    if variable in SIGNED:
        return "balance"
    if variable in ("salinity", "sss"):
        return "haline"
    if variable.startswith("chlorophyll"):
        return "algae"
    return "thermal" if variable in ("temperature", "sst") else "viridis"


def default_range(values: np.ndarray, variable: str) -> tuple[float, float]:
    if variable in CLASSES:
        return 0.0, float(CLASSES[variable][1])
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.quantile(finite, [0.01, 0.99])
    if variable in SIGNED:
        limit = max(abs(low), abs(high)) or 1.0
        return -float(limit), float(limit)
    return (float(low), float(high)) if high > low else (float(low) - 1, float(high) + 1)


def colourise(values: np.ndarray, palette: str, low: float, high: float, log: bool = False) -> np.ndarray:
    """(..., 4) RGBA bytes; missing values are transparent."""
    stops = np.asarray(PALETTES[palette], "float64")
    if log and low > 0:
        t = (np.log(np.maximum(values, low)) - np.log(low)) / ((np.log(high) - np.log(low)) or 1.0)
    else:
        t = (values - low) / ((high - low) or 1.0)
    t = np.clip(np.nan_to_num(t), 0, 1) * (len(stops) - 1)
    lower = np.minimum(t.astype(int), len(stops) - 2)
    weight = (t - lower)[..., None]
    rgb = stops[lower] * (1 - weight) + stops[lower + 1] * weight
    alpha = np.where(np.isfinite(values), 255, 0)[..., None]
    return np.concatenate([np.round(rgb), alpha], axis=-1).astype("uint8")
