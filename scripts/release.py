"""Freeze the models and score them on the test and sealed years.

  python scripts/release.py freeze                 record the exact files that are released
  python scripts/release.py test                   score them on 2023-2024
  python scripts/release.py sealed --open-sealed   the one look at 2025 for this release
  python scripts/release.py provenance             write what data is on disk

Run freeze only when every choice has been made: after it, a change of models means a new release,
and the sealed year cannot be scored again with it.
"""

import argparse
import sys
import warnings

from aquadepth import data
from modelmatch import release, report
from oceandata import provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["freeze", "test", "sealed", "provenance"])
    parser.add_argument("--open-sealed", action="store_true", help="required to read the sealed year")
    parser.add_argument("--reproducing", action="store_true",
                        help="score other models on the sealed year, recorded as a reproduction")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    say = lambda text: print(f"  {text}", flush=True)
    if args.command == "provenance":
        count = provenance.write(report.REPORTS / "provenance.md")
        print(f"wrote reports/provenance.md ({count} sources)")
        return 0
    try:
        data.prepare(log=say)  # cubes of every processed year; statistics stay those of the training years
        if args.command == "freeze":
            manifest = release.freeze()
            print(f"frozen {len(manifest['files'])} model files as release {release.identity(manifest)}")
            return 0
        manifest = release.verify()
        if args.command == "test":
            path = release.score("test", log=say)
        else:
            if not args.open_sealed:
                print("The sealed year is read once. Add --open-sealed when the release is final.")
                return 1
            path = release.score("sealed", release.open_sealed(manifest, args.reproducing), log=say)
    except (release.ReleaseError, RuntimeError) as error:
        print(error)
        return 1
    print(f"wrote {path.name} and its tables in reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
