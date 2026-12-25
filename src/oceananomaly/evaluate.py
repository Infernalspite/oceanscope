"""Which detector finds the events that observations show? (the Phase 9 gate)

An observed event is an Argo profile (or an INCOIS grid box and month) that departs from normal by
at least two spreads and half a degree somewhere in the upper 200 m. Detectors see the gridded
field only, and are scored on whether they flag the same place and time.
"""

from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aquadepth import data
from modelmatch import report
from oceananomaly.detectors import upper_levels
from oceandata import profiles
from oceandata.domain import load_domain

EVENT_Z, EVENT_C = 2.0, 0.5
INCOIS_LAYER = (50, 200)


def observed_events(samples: pd.DataFrame, baseline) -> pd.DataFrame:
    """`samples` (with cell and day) plus whether the float saw an event, warm or of either sign."""
    observed = profiles.temperatures(samples)
    climatology = data.statistics()["target_cycle"]
    levels = upper_levels()
    warm = np.zeros(len(samples), bool)
    either = np.zeros(len(samples), bool)
    for day, group in samples.groupby("day"):
        rows, i, j = group.index.to_numpy(), group.i.to_numpy(), group.j.to_numpy()
        when = np.array([day], "datetime64[D]")
        anomaly = observed[rows] - data.evaluate_cycle(climatology, when)[0][:, i, j].T
        mean = baseline.at("mean", when)[0][:, i, j].T
        std = np.maximum(baseline.at("std", when)[0][:, i, j].T, 0.1)
        with np.errstate(invalid="ignore"):
            z = ((anomaly - mean) / std)[:, levels]
            large = np.abs(anomaly[:, levels]) >= EVENT_C
            warm[rows] = ((z >= EVENT_Z) & large).any(axis=1)
            either[rows] = ((np.abs(z) >= EVENT_Z) & large).any(axis=1)
    return samples.assign(warm_event=warm, any_event=either)


def scores_on(detector, series, baseline, days: np.ndarray, chunk: int = 45) -> dict:
    """{day: (lat, lon) score}, computed in runs of days with the history each detector needs."""
    wanted = np.unique(np.asarray(days, "datetime64[D]"))
    after = getattr(detector, "context", 0) if detector.name == "heatwave" else 0
    out: dict = {}
    start = 0
    while start < len(wanted):
        here = wanted[start:][wanted[start:] < wanted[start] + chunk]
        span = np.arange(here[0] - detector.context, here[-1] + 1 + after)
        scores = detector.scores(series(span), span, baseline)
        for day in here:
            out[day] = scores[int((day - span[0]).astype(int))]
        start += len(here)
    return out


def contingency(truth: np.ndarray, score: np.ndarray) -> dict:
    """Skill of `score >= 1` against what was observed, and of the score itself as a ranking."""
    valid = np.isfinite(score)
    truth, score = truth[valid], score[valid]
    flag = score >= 1.0
    hits = int((flag & truth).sum())
    misses, false = int((~flag & truth).sum()), int((flag & ~truth).sum())
    rate = lambda top, bottom: float(top / bottom) if bottom else float("nan")
    ranked = 0 < truth.sum() < len(truth)
    return {"cases": len(truth), "events": int(truth.sum()), "flagged": int(flag.sum()),
            "detected": rate(hits, hits + misses), "false_alarm_ratio": rate(false, hits + false),
            "csi": rate(hits, hits + misses + false),
            "auc": float(roc_auc_score(truth, score)) if ranked else float("nan")}


def compare(detectors: dict, series, baseline, samples: pd.DataFrame, log=print) -> pd.DataFrame:
    """One row per detector and kind of event, on float profiles."""
    samples = observed_events(samples.reset_index(drop=True), baseline)
    rows = []
    for name, detector in detectors.items():
        fields = scores_on(detector, series, baseline, samples.day.to_numpy())
        score = np.array([fields[np.datetime64(r.day, "D")][r.i, r.j] for r in samples.itertuples()])
        for kind in ("any_event", "warm_event"):
            rows.append({"detector": name, "events_of": kind.split("_")[0],
                         **contingency(samples[kind].to_numpy(), score)})
        log(f"{name}: scored against {len(samples)} profiles")
    return pd.DataFrame(rows)


def incois_events(grid: dict, training: list[int], months: np.ndarray) -> np.ndarray:
    """(month, lat, lon) events in an INCOIS grid, judged against its own training-period months."""
    levels = np.flatnonzero((grid["depth"] >= INCOIS_LAYER[0]) & (grid["depth"] <= INCOIS_LAYER[1]))
    stamps = grid["time"].astype("datetime64[M]")
    every = np.unique(stamps)
    monthly = np.stack([np.nanmean(grid["temperature"][stamps == m][:, levels], axis=0) for m in every])
    year = every.astype("datetime64[Y]").astype(int) + 1970
    calendar = every.astype(int) % 12
    out = np.zeros((len(months), *monthly.shape[2:]), bool)
    for n, month in enumerate(months):
        past = monthly[np.isin(year, training) & (calendar == month.astype(int) % 12)]
        now = monthly[every == month]
        if len(past) < min(5, len(training)) or not len(now):
            continue
        with np.errstate(invalid="ignore"):
            anomaly = now[0] - np.nanmean(past, axis=0)
            z = anomaly / np.maximum(np.nanstd(past, axis=0), 0.1)
            out[n] = ((np.abs(z) >= EVENT_Z) & (np.abs(anomaly) >= EVENT_C)).any(axis=0)
    return out


def compare_incois(detectors: dict, series, baseline, grid: dict, days: np.ndarray, log=print) -> pd.DataFrame:
    """One row per detector, on INCOIS grid boxes and whole months."""
    domain = load_domain()
    months = np.unique(days.astype("datetime64[M]"))
    months = months[np.isin(months, grid["time"].astype("datetime64[M]"))]
    if not len(months):
        return pd.DataFrame()
    events = incois_events(grid, data.training_years(), months)
    half = 0.5 * float(np.median(np.diff(grid["lat"]))) if len(grid["lat"]) > 1 else 0.5
    rows = []
    for name, detector in detectors.items():
        chosen = days[np.isin(days.astype("datetime64[M]"), months)]
        fields = scores_on(detector, series, baseline, chosen)
        truth, score = [], []
        for n, month in enumerate(months):
            stack = np.stack([fields[d] for d in chosen if d.astype("datetime64[M]") == month])
            for a, lat in enumerate(grid["lat"]):
                for b, lon in enumerate(grid["lon"]):
                    box = stack[:, np.abs(domain.lat - lat) <= half][:, :, np.abs(domain.lon - lon) <= half]
                    box = box[np.isfinite(box)]
                    if box.size:
                        truth.append(events[n, a, b])
                        # the box is flagged when a quarter of its cell-days are
                        score.append(np.quantile(box, 0.75))
        rows.append({"detector": name, "events_of": "any",
                     **contingency(np.array(truth, bool), np.array(score, "float64"))})
        log(f"{name}: scored against {len(truth)} INCOIS box-months")
    return pd.DataFrame(rows)


def write_report(tables: dict, default: str, notes: list[str] | None = None) -> None:
    lines = ["# Anomaly detectors compared on observed events", "", f"Written {date.today()}.", "",
             (f"An observed event is a departure of at least {EVENT_Z} spreads and {EVENT_C} °C from normal "
             "in the upper 200 m. Detected = share of observed events flagged; false alarm ratio = share of "
             "flags with no observed event; AUC ranks the detectors independently of their thresholds."),
             "", f"Default detector: **{default}**.", *(notes or [])]
    for title, table in tables.items():
        lines += ["", f"## {title}", "",
                  "| Detector | Events | Cases | Observed | Flagged | Detected | False alarm ratio | CSI | AUC |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.detector} | {r.events_of} | {r.cases} | {r.events} | {r.flagged} | {r.detected:.2f} "
                  f"| {r.false_alarm_ratio:.2f} | {r.csi:.2f} | {r.auc:.2f} |" for r in table.itertuples()]
    report.REPORTS.mkdir(exist_ok=True)
    (report.REPORTS / "anomalies.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.concat([t.assign(against=k) for k, t in tables.items()]).to_csv(report.REPORTS / "anomalies.csv",
                                                                        index=False)
