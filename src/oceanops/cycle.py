"""One operating cycle: fetch, process, prepare, estimate, summarise."""

import json
import traceback
from datetime import UTC, date, datetime

import numpy as np

from aquadepth import data, predictions, registry
from modelmatch import report
from oceandata import process, profiles, recent, runner

# processed stores that recent days can change
STORES = ("ostia_nrt", "duacs_nrt", "wind_nrt", "oscar_interim", "oscar_nrt", "ccmp", "smap", "smos")


def fetch(today: date, days: int, log) -> None:
    """Download the recent days of every near-real-time feed. A missing day is not an error."""
    wanted = recent.days_back(today, days)
    for build in (recent.copernicus_jobs, recent.nasa_jobs, recent.smos_jobs, recent.float_jobs):
        try:
            jobs = build(wanted)
        except Exception as error:  # noqa: BLE001 - one unreachable provider must not stop the other
            log(f"fetch: cannot list ({type(error).__name__}: {str(error)[:200]})")
            continue
        got = 0
        for job in jobs:
            if job.done:
                continue
            try:
                runner.execute(job, attempts=2, pause=10)
                got += 1
            except Exception as error:  # noqa: BLE001 - usually the day is not published yet
                log(f"fetch: {job.source} {job.target.stem} not available ({type(error).__name__})")
        log(f"fetch: {got} new files from {build.__name__.removesuffix('_jobs')}")


def prepare(today: date, days: int, log) -> None:
    """Rebuild the stores and cubes of the years the recent days fall in, and the float tables."""
    # late NASA files can fall in the year before the recent days
    years = sorted({d.year for d in recent.days_back(today, max(days, recent.LATE_DAYS))})
    for year in years:
        for source in STORES:
            log(f"store {source} {year}: {process.build(source, year)}")
    log(f"float tables: {profiles.build_tables()}")
    if not (data.CACHE / "stats.json").exists():
        log("cubes: skipped, no training statistics yet (scripts/prepare.py)")
        return
    for year in years:
        log(f"cube {year}: {data.build_year(year)}")


def estimate(today: date, days: int, log) -> list[str]:
    """Reconstruct every recent day that has inputs; returns the days done."""
    model = registry.default_model()
    if model is None:
        log("estimate: no trained model yet")
        return []
    done = []
    wanted = recent.days_back(today, days)
    cubes = model.cubes(sorted({d.year for d in wanted}))
    available = set(cubes.days(require_target=False).tolist())
    for day in wanted:
        if day in available and predictions.temperature(model, np.datetime64(day, "D")) is not None:
            done.append(str(day))
    log(f"estimate: {len(done)} days reconstructed, newest {done[-1] if done else 'none'}")
    return done


def summarise(day: str, log) -> dict | None:
    """What the detectors and the uncertainty say about the newest day."""
    from api.fields import Fields

    fields = Fields()
    out: dict = {"date": day}
    interval = fields.interval(np.datetime64(day, "D"))
    if interval is not None:
        out["median_half_width_c"] = float(np.nanmedian((interval["high"] - interval["low"]) / 2))
    found = fields.unusual("aquadepth", np.datetime64(day, "D"))
    if found is not None:
        sea = np.isfinite(found["status"])
        out["share_of_sea_flagged"] = float((found["status"][sea] == 1).mean())
    log(f"summary: {out}")
    return out


def run(today: date, days: int = 10, log=print, steps: tuple = ("fetch", "prepare", "estimate", "summarise")) -> dict:
    status = {"started": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}", "errors": [], "days": [], "summary": None}

    def attempt(name: str, action):
        if name not in steps:
            return None
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - later steps may still work with what is there
            log(f"{name} failed: {type(error).__name__}: {str(error)[:300]}")
            status["errors"].append({"step": name, "error": f"{type(error).__name__}: {str(error)[:300]}",
                                     "where": traceback.format_exc(limit=3)[-600:]})
            return None

    attempt("fetch", lambda: fetch(today, days, log))
    attempt("prepare", lambda: prepare(today, days, log))
    status["days"] = attempt("estimate", lambda: estimate(today, days, log)) or []
    if status["days"]:
        status["summary"] = attempt("summarise", lambda: summarise(status["days"][-1], log))
    status["finished"] = f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}"
    folder = report.REPORTS / "operations"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status
