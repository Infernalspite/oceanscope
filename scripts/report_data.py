"""Write reports/coverage.md, and load observations and cyclone tracks into PostGIS.

  python scripts/report_data.py            coverage report only
  python scripts/report_data.py --db       also refresh the database tables
"""

import argparse
import sys
import warnings

from oceandata import coverage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", action="store_true", help="needs the database container and .env")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    print(f"wrote {coverage.write_report()}")
    if args.db:
        from oceandata import db

        with db.connect() as connection:
            print(f"profiles in PostGIS: {db.load_profiles(connection):,}")
            print(f"cyclone positions in PostGIS: {db.load_cyclones(connection):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
