"""Build or refresh the daily 0.25 degree stores from whatever has been downloaded.

  python scripts/process.py                          everything that changed
  python scripts/process.py --sources mur ccmp       some sources
  python scripts/process.py --years 2021 2023 --force
  python scripts/process.py --profiles               rebuild the Argo and in-situ tables
"""

import argparse
import sys
import traceback
from datetime import date

from oceandata import process


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", default=list(process.SOURCES), choices=process.SOURCES)
    parser.add_argument("--years", nargs="+", type=int, default=list(range(1993, date.today().year + 1)))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--profiles", action="store_true", help="rebuild the observation tables only")
    args = parser.parse_args()
    if args.profiles:
        from oceandata import profiles

        for name, rows in profiles.build_tables().items():
            print(f"{name}: {rows:,} rows", flush=True)
        return 0
    failed = 0
    for source in args.sources:
        built = []
        for year in args.years:
            try:
                if process.build(source, year, args.force) == "built":
                    built.append(year)
                    print(f"{source} {year}: built", flush=True)
            except Exception:  # noqa: BLE001 - one bad year must not stop the rest
                failed += 1
                print(f"{source} {year}: FAILED\n{traceback.format_exc()}", flush=True)
        print(f"{source}: {len(built)} stores rebuilt", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
