"""From raw downloads to model-ready cubes, redoing only what changed.

  python scripts/prepare.py                     stores, observation tables, statistics, cubes
  python scripts/prepare.py --years 2021 2022   limit the years
  python scripts/prepare.py --skip-stores       only statistics and cubes
"""

import argparse
import sys
import warnings
from datetime import date

from aquadepth import data
from oceandata import process, profiles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int)
    parser.add_argument("--skip-stores", action="store_true")
    parser.add_argument("--skip-profiles", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    if not args.skip_stores:
        wanted = {s for c in data.config()["channels"].values() for s, _ in c["sources"]}
        wanted |= {data.config()["target"]["source"], "armor3d_to", "armor3d_so"}
        years = args.years or range(data.training_years()[0], date.today().year + 1)
        for source in sorted(wanted):
            for year in years:
                try:
                    if process.build(source, year) == "built":
                        print(f"store {source} {year}", flush=True)
                except Exception as error:  # noqa: BLE001 - go on with the other sources
                    print(f"store {source} {year} FAILED: {type(error).__name__}: {error}", flush=True)
    if not args.skip_profiles:
        for name, rows in profiles.build_tables().items():
            print(f"table {name}: {rows:,} rows", flush=True)
    data.prepare(args.years)
    return 0


if __name__ == "__main__":
    sys.exit(main())
