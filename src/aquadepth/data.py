"""Model-ready daily cubes: inputs, missing-data masks and temperature anomalies.

Everything that is fitted (the climatology and the mean and spread of each channel) comes from the
training years only. The result is cached per year as memory-mapped arrays, so training does not
hold the record in memory. A missing value is stored as zero with its mask flag off.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from modelmatch.splits import load_splits
from oceandata import indices, process
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceandata.runner import DATA, ROOT

CACHE = DATA / "cache"
CONFIG = ROOT / "configs" / "model.yaml"


@cache
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def channel_names() -> list[str]:
    return list(config()["channels"])


def year_days(year: int) -> np.ndarray:
    return np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]")


def harmonics(days: np.ndarray, count: int) -> np.ndarray:
    """(days, 1 + 2 * count) design matrix of the annual cycle."""
    days = np.asarray(days, "datetime64[D]")
    start = days.astype("datetime64[Y]").astype("datetime64[D]")
    angle = 2 * np.pi * (days - start).astype(float) / 365.25
    columns = [np.ones_like(angle)]
    for k in range(1, count + 1):
        columns += [np.cos(k * angle), np.sin(k * angle)]
    return np.stack(columns, axis=1)


# ---------------------------------------------------------------- reading the stores
def _read(source: str, variable: str, year: int):
    ds = process.open_year(source, year)
    if ds is None or variable not in ds:
        return None
    with ds:
        days = ds.time.values.astype("datetime64[D]")
        values = ds[variable].values
    return days, values


def _full_year(year: int, days: np.ndarray, values: np.ndarray) -> np.ndarray:
    calendar = year_days(year)
    out = np.full((calendar.size, *values.shape[1:]), np.nan, "float32")
    out[(days - calendar[0]).astype(int)] = values
    return out


def channel_year(name: str, year: int) -> np.ndarray | None:
    """(days of the year, lat, lon), NaN where no source in the channel's list has the day."""
    result = None
    for source, variable in config()["channels"][name]["sources"]:
        found = _read(source, variable, year)
        if found is None:
            continue
        field = _full_year(year, *found)
        if result is None:
            result = field
            continue
        empty = ~np.isfinite(result).any(axis=(1, 2))
        result[empty] = field[empty]
    return result


def target_year(year: int) -> np.ndarray | None:
    """(days, depth, lat, lon) reanalysis temperature, NaN on land, below the sea floor and on gaps."""
    target = config()["target"]
    found = _read(target["source"], target["variable"], year)
    if found is None:
        return None
    field = _full_year(year, *found)
    field[:, ~seafloor_mask()] = np.nan
    return field


# ---------------------------------------------------------------- climatology
class NormalEquations:
    """Per-cell least squares on the annual cycle, accumulated one year at a time."""

    def __init__(self, shape: tuple, terms: int):
        self.shape, self.terms = shape, terms
        cells = int(np.prod(shape))
        self.xtx = np.zeros((cells, terms * terms))
        self.xty = np.zeros((terms, cells))
        self.count = np.zeros(cells)

    def add(self, design: np.ndarray, field: np.ndarray) -> None:
        values = field.reshape(len(design), -1)
        valid = np.isfinite(values)
        products = (design[:, :, None] * design[:, None, :]).reshape(len(design), -1)
        for start in range(0, values.shape[1], 40_000):  # in pieces, to keep memory low
            piece = slice(start, start + 40_000)
            weight = valid[:, piece].astype("float64")
            self.xtx[piece] += weight.T @ products
            self.xty[:, piece] += design.T @ np.where(valid[:, piece], values[:, piece], 0.0)
            self.count[piece] += weight.sum(axis=0)

    def solve(self, min_samples: int) -> np.ndarray:
        """(terms, *shape) coefficients; NaN where a cell has no data at all."""
        k = self.terms
        matrices = self.xtx.reshape(-1, k, k)
        result = np.full((k, self.count.size), np.nan, "float32")
        full = self.count >= min_samples
        if full.any():
            solved = np.linalg.solve(matrices[full] + 1e-6 * np.eye(k), self.xty.T[full][..., None])
            result[:, full] = solved[..., 0].T
        few = (self.count > 0) & ~full
        result[:, few] = 0.0
        result[0, few] = self.xty[0, few] / self.count[few]
        return result.reshape((k, *self.shape))


def evaluate_cycle(coefficients: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Climatology on the given days: (days, *shape)."""
    design = harmonics(days, (coefficients.shape[0] - 1) // 2)
    return np.tensordot(design, coefficients, axes=(1, 0)).astype("float32")


# ---------------------------------------------------------------- statistics
def training_years() -> list[int]:
    first, last = load_splits()["train"]
    return list(range(first.year, last.year + 1))


def training_record(cubes: "Cubes", days) -> dict:
    """What a model was fitted on, kept with the model so that its scores can say so."""
    return {"first": str(days[0]), "last": str(days[-1]), "days": len(days),
            "missing": cubes.describe()["unavailable"], "statistics": cubes.stats["meta"]["fingerprint"]}


def statistics_changed(record: dict | None) -> bool:
    """Whether a model was fitted with other input scaling than the cubes have now. Its output would then
    be wrong without any error, so it must not be used."""
    if not record or "statistics" not in record or not (CACHE / "stats.json").exists():
        return False
    return record["statistics"] != statistics()["meta"]["fingerprint"]


def training_notes(record: dict | None) -> list[str]:
    """The lines a score table carries about the fit, so that partial data cannot pass unnoticed."""
    if not record:
        return ["**Preliminary:** this model does not record what it was fitted on; fit it again."]
    first, last = load_splits()["train"]
    wanted = (last - first).days + 1
    notes = [f"Fitted on {record['days']} training days ({record['first']} to {record['last']})."]
    if record["days"] < 0.95 * wanted:
        notes.append(f"**Preliminary:** only {record['days']} of the {wanted} days of the training period "
                     f"({first} to {last}) had data.")
    if record["missing"]:
        notes.append(f"Inputs with no training data: {', '.join(record['missing'])}.")
    return notes


def _inputs_fingerprint(years: list[int]) -> str:
    parts = []
    sources = {(s, v) for c in config()["channels"].values() for s, v in c["sources"]}
    sources.add((config()["target"]["source"], config()["target"]["variable"]))
    for source in sorted({s for s, _ in sources}):
        for year in years:
            path = process.store_path(source, year)
            if path.exists():
                parts.append(f"{source}:{year}:{process.stored_fingerprint(path)}")
    text = "|".join(parts) + json.dumps(config()["channels"], sort_keys=True) + json.dumps(config()["climatology"])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def fit_statistics() -> dict:
    """Climatology, mean and spread of every channel, from whatever training years are processed."""
    settings = config()["climatology"]
    terms = 1 + 2 * settings["harmonics"]
    domain = load_domain()
    plane = (domain.lat.size, domain.lon.size)
    used: dict[str, list[int]] = {}
    arrays: dict[str, np.ndarray] = {}

    def cycle_of(reader, shape, name) -> np.ndarray | None:
        equations = NormalEquations(shape, terms)
        for year in training_years():
            field = reader(year)
            if field is not None and np.isfinite(field).any():
                equations.add(harmonics(year_days(year), settings["harmonics"]), field)
                used.setdefault(name, []).append(year)
        return equations.solve(settings["min_samples"]) if name in used else None

    target = cycle_of(target_year, (len(domain.depths_m), *plane), "target")
    if target is None:
        raise RuntimeError("no processed target data in the training years yet")
    arrays["target_cycle"] = target

    total = np.zeros(len(domain.depths_m))
    number = np.zeros(len(domain.depths_m))
    for year in used["target"]:
        anomaly = target_year(year) - evaluate_cycle(target, year_days(year))
        total += np.nansum(anomaly**2, axis=(0, 2, 3))
        number += np.isfinite(anomaly).sum(axis=(0, 2, 3))
    arrays["target_std"] = np.sqrt(total / np.maximum(number, 1)).astype("float32")

    for name, channel in config()["channels"].items():
        if channel.get("anomaly"):
            coefficients = cycle_of(lambda year, n=name: channel_year(n, year), plane, name)
            if coefficients is None:
                continue
            arrays[f"cycle_{name}"] = coefficients
        count, total, squares = 0, 0.0, 0.0
        for year in training_years():
            field = channel_year(name, year)
            if field is None:
                continue
            if channel.get("anomaly"):
                field = field - evaluate_cycle(arrays[f"cycle_{name}"], year_days(year))
            values = field[np.isfinite(field)].astype("float64")
            count += values.size
            total += values.sum()
            squares += (values**2).sum()
            if values.size and not channel.get("anomaly"):
                used.setdefault(name, []).append(year)
        if count:
            mean = total / count
            arrays[f"scale_{name}"] = np.array([mean, max(np.sqrt(squares / count - mean**2), 1e-12)])

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / "stats.npz", **arrays)
    meta = {"fingerprint": _inputs_fingerprint(training_years()), "years": used,
            "unavailable": [n for n in channel_names() if f"scale_{n}" not in arrays]}
    (CACHE / "stats.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    statistics.cache_clear()
    return meta


@cache
def statistics() -> dict:
    with np.load(CACHE / "stats.npz") as stored:
        result = dict(stored)
    result["meta"] = json.loads((CACHE / "stats.json").read_text(encoding="utf-8"))
    return result


def statistics_current() -> bool:
    path = CACHE / "stats.json"
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8"))["fingerprint"] == _inputs_fingerprint(training_years())


# ---------------------------------------------------------------- yearly cache
def _paths(year: int) -> dict[str, Path]:
    return {k: CACHE / f"{k}_{year}.npy" for k in ("inputs", "masks", "target")} | {
        "meta": CACHE / f"year_{year}.json"}


def build_year(year: int, force: bool = False) -> str:
    stats = statistics()
    paths = _paths(year)
    fingerprint = stats["meta"]["fingerprint"] + _inputs_fingerprint([year])
    if (not force and paths["meta"].exists()
            and json.loads(paths["meta"].read_text(encoding="utf-8"))["fingerprint"] == fingerprint):
        return "current"
    days = year_days(year)
    domain = load_domain()
    names = channel_names()
    shape = (days.size, len(names), domain.lat.size, domain.lon.size)
    inputs = np.lib.format.open_memmap(paths["inputs"], "w+", "float16", shape)
    masks = np.lib.format.open_memmap(paths["masks"], "w+", "uint8", shape)
    present = {}
    for k, name in enumerate(names):
        field = channel_year(name, year) if f"scale_{name}" in stats else None
        if field is None:
            inputs[:, k], masks[:, k] = 0, 0
            continue
        if config()["channels"][name].get("anomaly"):
            field = field - evaluate_cycle(stats[f"cycle_{name}"], days)
        mean, spread = stats[f"scale_{name}"]
        field = (field - mean) / spread
        valid = np.isfinite(field)
        inputs[:, k] = np.clip(np.where(valid, field, 0), -30, 30)
        masks[:, k] = valid
        present[name] = int(valid.any(axis=(1, 2)).sum())
    target = target_year(year)
    out = np.lib.format.open_memmap(paths["target"], "w+", "float16",
                                    (days.size, len(domain.depths_m), domain.lat.size, domain.lon.size))
    if target is None:
        out[:] = np.nan
        target_days = 0
    else:
        anomaly = target - evaluate_cycle(stats["target_cycle"], days)
        out[:] = anomaly
        target_days = int(np.isfinite(anomaly[:, 0]).any(axis=(1, 2)).sum())
    for array in (inputs, masks, out):
        array.flush()
    paths["meta"].write_text(json.dumps({"fingerprint": fingerprint, "present": present,
                                         "target_days": target_days}), encoding="utf-8")
    return "built"


def cached_years() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in CACHE.glob("year_*.json"))


def prepare(years: list[int] | None = None, log=print) -> None:
    """Bring the statistics and the yearly cubes up to date with the processed stores."""
    if not statistics_current():
        meta = fit_statistics()
        log(f"statistics fitted on training years {meta['years'].get('target')}; "
            f"channels without training data: {meta['unavailable'] or 'none'}")
    statistics.cache_clear()
    if years is None:
        target = config()["target"]["source"]
        found = {int(p.stem) for p in (process.PROCESSED / target).glob("*.zarr")}
        years = sorted(y for y in found if y >= training_years()[0])
    for year in years:
        if build_year(year) == "built":
            log(f"cube {year} built")


# ---------------------------------------------------------------- serving samples
class Cubes:
    """Samples from the cached years.

    One input array has, for every lag, the chosen channels and their masks, then the context maps.
    """

    def __init__(self, years: list[int], channels: list[str] | None = None, lags: tuple = (0,),
                 target: str | None = None):
        self.quantity = target or "temperature"
        self.names = channels or channel_names()
        self.index = [channel_names().index(n) for n in self.names]
        self.lags = tuple(lags)
        self.stats = statistics()
        earlier = {y - 1 for y in years} & set(cached_years()) if max(self.lags) else set()
        self.years = sorted((set(years) | earlier) & set(cached_years()))
        if not self.years:
            raise RuntimeError(f"no cached cubes for {years}; run scripts/prepare.py")
        self.inputs_of, self.masks_of, self.target_of = {}, {}, {}
        for year in self.years:
            paths = _paths(year)
            self.inputs_of[year] = np.load(paths["inputs"], mmap_mode="r")
            self.masks_of[year] = np.load(paths["masks"], mmap_mode="r")
            self.target_of[year] = np.load(paths["target"], mmap_mode="r")
        if self.quantity != "temperature":
            self._use_quantity(paths["target"])
        self.requested = set(years)
        self.static = self._static()
        first, last = str(training_years()[0]), str(training_years()[-1])
        self.index_series = [(series, series[first:last].mean(), series[first:last].std() or 1.0)
                             for series in (indices.oni(), indices.dmi())]

    def _use_quantity(self, like: Path) -> None:
        """Swap the temperature target and its statistics for those of another quantity."""
        from aquadepth import targets

        own = targets.statistics(self.quantity)
        meta = dict(self.stats["meta"])
        meta["years"] = meta["years"] | {"target": targets.fitted_years(self.quantity)}
        self.stats = dict(self.stats) | {"target_cycle": own["cycle"], "target_std": own["std"], "meta": meta}
        shape = np.load(like, mmap_mode="r").shape
        for year in self.years:
            path = targets.cube_path(self.quantity, year)
            # a year without the quantity can still be estimated, it just has nothing to learn from
            self.target_of[year] = (np.load(path, mmap_mode="r") if path.exists()
                                    else np.broadcast_to(np.float16(np.nan), (len(year_days(year)), *shape[1:])))

    # -- days --
    def days(self, require_target: bool = True) -> np.ndarray:
        """Days of the requested years that have any input (and, if asked, a target)."""
        out = []
        for year in sorted(self.requested & set(self.years)):
            calendar = year_days(year)
            usable = self.masks_of[year][:, self.index].any(axis=(1, 2, 3))
            if require_target:
                usable &= np.isfinite(self.target_of[year][:, 0]).any(axis=(1, 2))
            out.append(calendar[usable])
        return np.concatenate(out) if out else np.array([], "datetime64[D]")

    def having(self, days: np.ndarray, channels: list[str]) -> np.ndarray:
        """The days on which every one of these channels has data."""
        wanted = [channel_names().index(n) for n in channels]
        keep = []
        for day in days:
            year, position = self._locate(day)
            keep.append(bool(self.masks_of[year][position][wanted].any(axis=(1, 2)).all()))
        return days[np.array(keep, bool)] if len(days) else days

    def split_days(self, split: str, require_target: bool = True) -> np.ndarray:
        first, last = load_splits()[split]
        days = self.days(require_target)
        return days[(days >= np.datetime64(first)) & (days <= np.datetime64(last))]

    def _locate(self, day) -> tuple[int, int]:
        day = np.datetime64(day, "D")
        year = int(str(day)[:4])
        return year, int((day - np.datetime64(f"{year}-01-01")).astype(int))

    # -- context --
    def _static(self) -> np.ndarray:
        domain = load_domain()
        lat = np.repeat((2 * (domain.lat - 5) / 25 - 1)[:, None], domain.lon.size, axis=1)
        lon = np.repeat((2 * (domain.lon - 45) / 60 - 1)[None, :], domain.lat.size, axis=0)
        floor = np.log1p(indices.bathymetry()) / np.log(6000) * 2 - 1
        return np.stack([lat, lon, floor]).astype("float32")

    def context(self, day, rows: slice = slice(None), columns: slice = slice(None)) -> np.ndarray:
        static = self.static[:, rows, columns]
        angle = harmonics(np.array([day], "datetime64[D]"), 1)[0]
        values = [angle[2], angle[1]]
        for series, mean, spread in self.index_series:
            value, _ = indices.daily(series, np.array([day], "datetime64[D]"))
            values.append((float(value[0]) - mean) / spread)
        maps = [np.full(static.shape[1:], v, "float32") for v in values]
        return np.concatenate([np.stack(maps), static])

    @property
    def size(self) -> int:
        return 2 * len(self.names) * len(self.lags) + len(config()["context"])

    def inputs(self, day, window: tuple | None = None) -> np.ndarray:
        """(size, lat, lon) input of one day. `window` = (row, column, height, width) cuts a patch."""
        rows, columns = slice(None), slice(None)
        if window:
            r, c, h, w = window
            rows, columns = slice(r, r + h), slice(c, c + w)
        parts = []
        for lag in self.lags:
            year, position = self._locate(np.datetime64(day, "D") - np.timedelta64(lag, "D"))
            if year in self.inputs_of:
                # cut the window before choosing channels: choosing copies, and a day is ten patches big
                values = self.inputs_of[year][position, :, rows, columns][self.index]
                flags = self.masks_of[year][position, :, rows, columns][self.index]
            else:
                values = flags = np.zeros((len(self.index), *self.static[0, rows, columns].shape))
            parts += [np.asarray(values, "float32"), np.asarray(flags, "float32")]
        parts.append(self.context(day, rows, columns))
        return np.concatenate(parts)

    def target(self, day, window: tuple | None = None) -> np.ndarray:
        """(depth, lat, lon) temperature anomaly in degrees C, NaN where there is none."""
        year, position = self._locate(day)
        field = self.target_of[year][position]
        if window:
            r, c, h, w = window
            field = field[:, r:r + h, c:c + w]
        return np.asarray(field, "float32")

    def climatology(self, days: np.ndarray) -> np.ndarray:
        return evaluate_cycle(self.stats["target_cycle"], np.asarray(days, "datetime64[D]"))

    def describe(self) -> dict:
        """What the samples are made of, for the record of a training run."""
        unavailable = [n for n in self.names if f"scale_{n}" not in self.stats]
        return {"channels": self.names, "unavailable": unavailable, "lags": list(self.lags),
                "training_years": self.stats["meta"]["years"].get("target", []),
                "days": len(self.days())}


def day_table(days: np.ndarray) -> pd.DataFrame:
    """Season labels for a list of days, used to split scores by monsoon."""
    month = pd.DatetimeIndex(days).month
    season = np.select([month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9])],
                       ["winter_monsoon", "spring_intermonsoon", "summer_monsoon"], "autumn_intermonsoon")
    return pd.DataFrame({"day": days, "season": season, "year": pd.DatetimeIndex(days).year})
