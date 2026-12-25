"""Rebuild everything from a fresh clone, one step at a time.

  python scripts/reproduce.py --list              the steps and their commands
  python scripts/reproduce.py                     every step from the first
  python scripts/reproduce.py --from prepare      continue from a step
  python scripts/reproduce.py --only baselines    one step

Needs the accounts and services of docs/setup.md. Downloads are resumable and take days on a slow
connection; every step can be stopped and run again. The sealed year is not part of this: see
scripts/release.py.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS: dict[str, list[list[str]]] = {
    "check": [["scripts/check_env.py"]],
    "download": [["scripts/download.py", p]
                 for p in ("copernicus", "nasa", "mur", "ascat", "open", "smos", "incois")],
    "process": [["scripts/process.py"]],
    "coverage": [["scripts/report_data.py"]],
    "prepare": [["scripts/prepare.py"]],
    "baselines": [["scripts/baselines.py"]],
    "experiments": [["scripts/experiments.py", s]
                    for s in ("exp1", "inputs", "conditioning", "physics", "finetune", "freeze")],
    "correction": [["scripts/correct.py"], ["scripts/correct.py", "--residuals", "calibration"]],
    "uncertainty": [["scripts/uncertainty.py"]],
    "explain": [["scripts/explain.py"]],
    "anomaly": [["scripts/anomaly.py"]],
    "products": [["scripts/oceantime.py", "check"], ["scripts/oceantime.py", "denial"]],
    "extensions": [["scripts/extensions.py", e] for e in ("salinity", "chlorophyll", "continuous")],
    "release": [["scripts/release.py", c] for c in ("freeze", "test", "provenance")],
    "paper": [["paper/build.py"]],
}


def chosen(start: str | None = None, only: str | None = None) -> list[str]:
    names = list(STEPS)
    if only:
        return [only]
    return names[names.index(start):] if start else names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--from", dest="start", choices=list(STEPS))
    parser.add_argument("--only", choices=list(STEPS))
    args = parser.parse_args()
    for name in chosen(args.start, args.only):
        for command in STEPS[name]:
            print(f"[{name}] python {' '.join(command)}", flush=True)
            if args.list:
                continue
            if subprocess.run([sys.executable, *command], cwd=ROOT, check=False).returncode:
                print(f"Step '{name}' failed. Fix the cause, then: python scripts/reproduce.py --from {name}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
