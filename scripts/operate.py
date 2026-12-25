"""Near-real-time operation: fetch the newest days, process them and estimate the ocean for each.

  python scripts/operate.py --once                 one cycle, then exit
  python scripts/operate.py --every-hours 24       keep running
  python scripts/operate.py --once --days 3        look three days back

Each step is tried even if an earlier one failed; what happened is written to
reports/operations/status.json. Statistics and models stay the ones fitted on the training years.
"""

import argparse
import sys
import time
import warnings
from datetime import UTC, datetime

from oceandata import runner
from oceanops import cycle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--every-hours", type=float, default=24)
    parser.add_argument("--days", type=int, default=10, help="how far back to look for new data")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    lock = runner.claim(runner.DATA / "logs" / "operate.lock")
    if lock is None:
        print("Operation is already running.")
        return 1
    say = lambda text: runner.log("operate", text)
    while True:
        status = cycle.run(datetime.now(UTC).date(), args.days, log=say)
        if args.once:
            return 0 if not status["errors"] else 1
        time.sleep(args.every_hours * 3600)


if __name__ == "__main__":
    sys.exit(main())
