"""The last few days of the near-real-time feeds, for daily operation.

The long records are downloaded in multi-month blocks. Waiting for a block to fill would leave the
newest days out, so each recent day is also fetched as its own small file (kept, like all downloads).
"""

from datetime import date, timedelta
from pathlib import Path

from oceandata import copernicus, nasa, open_sources, regrid
from oceandata.runner import DATA, Job

COPERNICUS = ("ostia_nrt", "duacs_nrt", "wind_nrt")
# "interim" currents replace the near-real-time ones for the days they cover, so both are fetched
NASA = ("oscar_interim", "oscar_nrt", "ccmp", "smap")
# NASA publishes these weeks after the day they describe (on 25 December 2026 the newest salinity was
# 14 days old, currents 23 and winds 55), so they are looked for further back than the other feeds.
LATE_DAYS = 90


def folder(source: str, root: Path | None = None) -> Path:
    return (root or DATA) / "raw" / source / "recent"


def files(source: str, year: int, root: Path | None = None) -> list[Path]:
    return sorted(folder(source, root).glob(f"{year}????.nc"))


def days_back(today: date, count: int) -> list[date]:
    """The `count` days before today, oldest first."""
    return [today - timedelta(days=k) for k in range(count, 0, -1)]


def copernicus_jobs(days: list[date], sources=COPERNICUS) -> list[Job]:
    config = copernicus.load_config()["copernicus"]
    lat_edges, lon_edges = regrid.target_edges()
    lat, lon = (float(lat_edges[0]), float(lat_edges[-1])), (float(lon_edges[0]), float(lon_edges[-1]))
    jobs = []
    for source in sources:
        product = config[source]
        for day in days:

            def run(path: Path, product=product, day=day) -> None:
                ds = copernicus._open(product, lat, lon, day, day, 0.125).load()
                if not all(ds.sizes.values()):
                    raise ValueError("the day is not published yet")
                if product["mode"] == "daily":
                    ds = copernicus._daily_tile(product, ds)
                else:
                    ds = copernicus._native_tile(product, ds)
                copernicus.write(ds, path)

            jobs.append(Job(source, folder(source) / f"{day:%Y%m%d}.nc", run, 1))
    return jobs


def nasa_jobs(days: list[date], sources=NASA) -> list[Job]:
    """The NASA files of these days and of the LATE_DAYS up to the newest of them."""
    first = f"{min(days[0], days[-1] - timedelta(days=LATE_DAYS - 1)):%Y%m%d}"
    last = f"{days[-1]:%Y%m%d}"
    return [job for job in nasa.jobs_for(list(sources)) if first <= job.target.stem <= last]


def smos_jobs(days: list[date]) -> list[Job]:
    """One file of SMOS salinity for each day; the days are stamped at noon."""
    jobs = []
    for day in days:

        def run(path: Path, noon=f"{day}T12:00:00Z") -> None:
            # a failing server answers slowly, so one day is given far less time than a whole month
            open_sources.save(open_sources.smos_url(noon, noon), path, timeout=120)

        jobs.append(Job("smos", folder("smos") / f"{day:%Y%m%d}.nc", run, 1))
    return jobs


def float_jobs(days: list[date]) -> list[Job]:
    """One small file per profile that surfaced in the project area in these days."""
    table = open_sources._argo_index("ar_index_global_prof.txt.gz", max_age_days=0.5)
    fresh = table[table.date.fillna("").str[:8] >= f"{days[0]:%Y%m%d}"]
    fresh = fresh[fresh.latitude.between(*open_sources.WIDE_LAT) & fresh.longitude.between(*open_sources.WIDE_LON)]
    jobs = []
    for entry in fresh.file:
        name = entry.split("/")[-1]

        def run(path: Path, entry=entry) -> None:
            open_sources.save(f"{open_sources.GDAC}/dac/{entry}", path)

        jobs.append(Job("argo_recent", DATA / "raw" / "argo_recent" / name, run, 1))
    return jobs
