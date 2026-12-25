"""Everything unusual about one day, ready for the platform and the reports."""

import json
from pathlib import Path

import numpy as np

from aquadepth import data
from oceananomaly import baseline as normal
from oceananomaly import gating, heatwaves, structure
from oceananomaly.detectors import all_detectors
from oceandata.masks import seafloor_mask

AROUND = 15  # days either side that decide whether a heatwave is running


def choose(name: str, folder: Path | None = None) -> None:
    (folder or normal.FOLDER).joinpath("default.json").write_text(json.dumps({"default": name}), encoding="utf-8")


class Analysis:
    """The fitted detectors and their baseline, loaded from disk."""

    def __init__(self, folder: Path | None = None):
        folder = folder or normal.FOLDER
        self.baseline = normal.Baseline(folder)
        self.detectors = {}
        for name, detector in all_detectors().items():
            try:
                self.detectors[name] = detector.load(folder)
            except FileNotFoundError:
                continue
        chosen = folder / "default.json"
        self.default = json.loads(chosen.read_text(encoding="utf-8"))["default"] if chosen.exists() else "zscore"

    def day(self, day, series, detector: str | None = None, half_width: np.ndarray | None = None,
            cubes: data.Cubes | None = None) -> dict:
        """Flags, categories and structure for one day of one source.

        `series(days)` returns anomalies (day, depth, lat, lon). Days after `day` that do not exist
        yet come back empty, so the same call serves near-real-time use.
        """
        day = np.datetime64(day, "D")
        used = self.detectors[detector or self.default]
        span = np.arange(day - AROUND, day + AROUND + 1)
        anomaly = series(span)
        here = AROUND
        if not np.isfinite(anomaly[here]).any():
            raise LookupError(f"nothing to analyse on {day}")
        score = used.scores(anomaly, span, self.baseline)[here]
        with np.errstate(invalid="ignore"):
            flag = score >= 1.0
        mean, warm = self.baseline.at("mean", span), self.baseline.at("warm", span)
        with np.errstate(invalid="ignore"):
            inside = heatwaves.events(anomaly > warm)
        category = heatwaves.category(anomaly[here], mean[here], warm[here], inside[here])
        temperature = anomaly[here] + data.evaluate_cycle(data.statistics()["target_cycle"], np.array([day]))[0]
        observed = gating.observed_share(cubes, day) if cubes is not None else np.ones(flag.shape, "float32")
        status = gating.gate(flag, anomaly[here], observed, half_width)
        sea = seafloor_mask()[0]
        return {"day": day, "detector": used.name, "anomaly": anomaly[here], "score": score,
                "status": np.where(sea, status, np.nan).astype("float32"),
                "heatwave": np.where(seafloor_mask(), category, np.nan).astype("float32"),
                "warming": structure.subsurface_warming(anomaly[here], day, self.baseline),
                "thermocline": structure.thermocline(temperature, day, self.baseline),
                "gradients": structure.unusual_gradients(temperature, day, self.baseline),
                "records": np.where(seafloor_mask(), structure.departures(anomaly[here], day, self.baseline),
                                    np.nan).astype("float32"),
                "uncertainty_checked": half_width is not None}
