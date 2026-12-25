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

# provider -> (module, downloads run at the same time)
PROVIDERS = {"copernicus": ("oceandata.copernicus", 2)}


def status() -> int:
    for provider, (module, _) in PROVIDERS.items():
        counts = defaultdict(lambda: [0, 0, 0.0])
        for job in importlib.import_module(module).jobs():
            row = counts[job.source]
            row[1] += 1
            if job.done:
                row[0] += 1
                row[2] += job.target.stat().st_size / 1e9
        print(f"{provider}")
        for source, (done, total, gigabytes) in counts.items():
            print(f"  {source:18s} {done:6d} / {total:<6d} files  {gigabytes:7.2f} GB")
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
    module, workers = PROVIDERS[args.provider]
    jobs = importlib.import_module(module).jobs(args.only)
    return 1 if run_jobs(args.provider, jobs, args.workers or workers) else 0


if __name__ == "__main__":
    sys.exit(main())
