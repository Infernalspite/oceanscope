"""Run download jobs: skip what is done, write atomically, retry, and log every result."""

import os
import shutil
import subprocess
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# no new download starts when the disk has less than this left
MIN_FREE_GB = 25
_log_lock = threading.Lock()
# sources whose files arrive uncompressed and shrink severalfold on disk
BULKY = frozenset({"argo", "argo_bgc", "argo_recent", "incois", "insitu", "smos"})


def compress(path: Path) -> None:
    """Have Windows store the file compressed. Programs reading it see exactly the same bytes.

    Elsewhere, and on a file system that cannot, the file is simply left as it is.
    """
    if os.name == "nt":
        subprocess.run(["compact", "/c", "/exe:lzx", str(path)], capture_output=True, check=False)


class DiskFull(Exception):
    pass


@dataclass
class Job:
    source: str
    target: Path  # the finished file; if it exists the job is done
    run: Callable[[Path], None]  # writes its result to the path it is given
    priority: int = 5

    @property
    def done(self) -> bool:
        return self.target.exists()


def log(name: str, message: str) -> None:
    folder = DATA / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    with _log_lock:
        with (folder / f"{name}.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)


def claim(path: Path):
    """Lock `path` for this process. Returns the open file, or None if another run holds it.

    Two runs of one provider would write over each other's partial files. The lock is released by the
    operating system when the process ends, however it ends.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def execute(job: Job, attempts: int = 4, pause: float = 30.0) -> None:
    """Run one job. The result appears under its final name only when it is complete."""
    if job.done:  # another provider may have fetched it while this one was working
        return
    job.target.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(job.target.parent).free / 1e9
    if free < MIN_FREE_GB:
        raise DiskFull(f"only {free:.0f} GB free, {MIN_FREE_GB} GB is kept in reserve")
    # one name per process: daily operation and a long download may be fetching the same file at once
    partial = job.target.with_name(f"{job.target.name}.{os.getpid()}.part")
    for attempt in range(1, attempts + 1):
        try:
            job.run(partial)
            partial.replace(job.target)
            if job.source in BULKY:
                compress(job.target)
            return
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(pause * attempt)


def run_jobs(name: str, jobs: list[Job], workers: int) -> int:
    """Run all unfinished jobs, most urgent first. Returns the number that failed."""
    todo = sorted((j for j in jobs if not j.done), key=lambda j: j.priority)
    log(name, f"start: {len(todo)} to do, {len(jobs) - len(todo)} already done, {workers} at a time")
    # files finished by an earlier run may still be at full size; ones already compressed are skipped quickly
    for job in jobs:
        if job.source in BULKY and job.done:
            compress(job.target)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        started = {}

        def timed(job: Job) -> float:
            started[job.target] = time.time()
            execute(job)
            return time.time() - started[job.target]

        futures = {pool.submit(timed, job): job for job in todo}
        for count, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            where = job.target.relative_to(DATA) if job.target.is_relative_to(DATA) else job.target.name
            try:
                seconds = future.result()
                size = job.target.stat().st_size / 1e6
                log(name, f"ok     [{count}/{len(todo)}] {where}  {size:.1f} MB  {seconds:.0f} s")
            except DiskFull as full:
                log(name, f"STOPPED: {full}. Free up space or add a drive, then run the same command again.")
                pool.shutdown(cancel_futures=True)
                return failed + 1
            except Exception as error:  # noqa: BLE001 - one bad job must not stop the rest
                failed += 1
                log(name, f"FAILED [{count}/{len(todo)}] {where}  {type(error).__name__}: {str(error)[:300]}")
                log(f"{name}_errors", f"{where}\n{traceback.format_exc()}")
    log(name, f"finished: {len(todo) - failed} ok, {failed} failed")
    return failed
