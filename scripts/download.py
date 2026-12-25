"""Download the full record. Safe to stop and restart: finished files are skipped.

  python scripts/download.py copernicus            run one provider
  python scripts/download.py copernicus --only ostia duacs
  python scripts/download.py status                what is done and what is left
"""

import argparse
import importlib
import sys
from collections import defaultdict

from oceandata.runner import DATA, claim, run_jobs

# provider -> (module, function that lists the jobs, downloads run at the same time)
PROVIDERS = {
    "copernicus": ("oceandata.copernicus", "jobs", 2),
    "nasa": ("oceandata.nasa", "subset_jobs", 4),
    "mur": ("oceandata.nasa", "mur_jobs", 6),
    "open": ("oceandata.open_sources", "jobs", 4),
    "ascat": ("oceandata.copernicus", "swath_jobs", 2),
    "inputs": ("oceandata.copernicus", "input_jobs", 3),
    "smos": ("oceandata.open_sources", "salinity_jobs", 2),
    "incois": ("oceandata.open_sources", "grid_jobs", 2),
}


def list_jobs(provider: str, only: list[str] | None = None):
    module, function, _ = PROVIDERS[provider]
    return getattr(importlib.import_module(module), function)(only)


def status() -> int:
    """Printed provider by provider: building the lists asks the providers, which takes a while."""
    for provider in PROVIDERS:
        print(f"{provider}", flush=True)
        counts = defaultdict(lambda: [0, 0, 0.0])
        try:
            jobs = list_jobs(provider)
        except Exception as error:  # noqa: BLE001 - one unreachable provider must not hide the others
            print(f"  cannot list: {type(error).__name__}: {str(error)[:150]}", flush=True)
            continue
        for job in jobs:
            row = counts[job.source]
            row[1] += 1
            if job.done:
                row[0] += 1
                row[2] += job.target.stat().st_size / 1e9
        for source, (done, total, gigabytes) in counts.items():
            print(f"  {source:18s} {done:6d} / {total:<6d} files  {gigabytes:7.2f} GB", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("provider", choices=[*PROVIDERS, "status"])
    parser.add_argument("--only", nargs="+", help="limit to these sources")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.provider == "status":
        return status()
    lock = claim(DATA / "logs" / f"{args.provider}.lock")
    if lock is None:
        print(f"A {args.provider} download is already running. See data/logs/{args.provider}.log.")
        return 2
    jobs = list_jobs(args.provider, args.only)
    return 1 if run_jobs(args.provider, jobs, args.workers or PROVIDERS[args.provider][2]) else 0


if __name__ == "__main__":
    sys.exit(main())
