"""The daily cycle: each step runs, a failing step does not stop the rest, and the outcome is written."""

import json
from datetime import date
from pathlib import Path

from aquadepth import registry, train
from modelmatch import report
from oceandata import process, recent
from oceandata.runner import Job
from oceanops import cycle

CNN = {"width": 8, "blocks": 2, "patch": 12, "batch": 4, "accumulate": 1, "epochs": 1, "steps_per_epoch": 5,
       "lr": 0.004, "gradient_weight": 0.0, "lags": [0]}


def test_recent_days(tmp_path):
    days = recent.days_back(date(2026, 3, 2), 3)
    assert [str(d) for d in days] == ["2026-02-27", "2026-02-28", "2026-03-01"]
    folder = recent.folder("ostia_nrt", tmp_path)
    folder.mkdir(parents=True)
    for name in ("20260228.nc", "20250101.nc", "20260228.nc.part"):
        (folder / name).write_bytes(b"x")
    assert [p.name for p in recent.files("ostia_nrt", 2026, tmp_path)] == ["20260228.nc"]


def test_late_nasa_files_are_still_looked_for(monkeypatch):
    stems = ["20260101", "20260310", "20260530", "20260601"]
    monkeypatch.setattr(recent.nasa, "jobs_for",
                        lambda names: [Job("ccmp", Path(f"{stem}.nc"), None, 1) for stem in stems])
    # a two-day window still reaches back far enough for a feed that publishes weeks late
    wanted = recent.nasa_jobs(recent.days_back(date(2026, 6, 1), 2))
    assert [job.target.stem for job in wanted] == ["20260310", "20260530"]
    # everything fetched is also rebuilt, including the currents that replace the near-real-time ones
    assert {"oscar_interim", "oscar_nrt"} <= set(recent.NASA) <= set(cycle.STORES)


def test_recent_smos_days_join_the_monthly_files(tmp_path, monkeypatch):
    monkeypatch.setattr(process, "DATA", tmp_path)
    monthly = tmp_path / "raw" / "smos" / "202611.nc"
    single = recent.folder("smos", tmp_path) / "20261201.nc"
    single.parent.mkdir(parents=True)
    monthly.write_bytes(b"x")
    single.write_bytes(b"x")
    assert process.daily_files("smos", 2026) == [monthly, single]
    jobs = recent.smos_jobs(recent.days_back(date(2026, 12, 3), 2))
    assert [job.target.name for job in jobs] == ["20261201.nc", "20261202.nc"]


def test_cycle_estimates_and_records(world, cubes, monkeypatch):
    model = train.GridModel(seed=0, variant="operate", **CNN)
    model.fit(cubes.train, cubes.train.days(), log=lambda *_: None)
    registry.set_default("cnn", model.path().name)
    monkeypatch.setattr(cycle, "report", report)

    def unreachable(*_):
        raise ConnectionError("no network")

    monkeypatch.setattr(cycle, "fetch", unreachable)
    lines = []
    status = cycle.run(date(2021, 6, 11), days=3, log=lines.append, steps=("fetch", "estimate", "summarise"))
    assert status["days"] == ["2021-06-08", "2021-06-09", "2021-06-10"]
    assert [e["step"] for e in status["errors"]] == ["fetch"]
    written = json.loads((report.REPORTS / "operations" / "status.json").read_text(encoding="utf-8"))
    assert written["days"] == status["days"] and written["summary"]["date"] == "2021-06-10"
    (model.path().parent / "default.json").unlink()
