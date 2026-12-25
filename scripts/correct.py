"""Train the float correction and run Experiment 2.

  python scripts/correct.py                  cross-fit, train both methods, compare on 2021, keep the best
  python scripts/correct.py --folds 0        skip cross-fitting (faster, weaker)
  python scripts/correct.py --residuals test calibration    store residuals of other splits for the platform

Needs a trained model (scripts/train.py) and the float tables (scripts/prepare.py).
"""

import argparse
import sys
import warnings

from aquadepth import correction, data, registry
from modelmatch import experiment2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--residuals", nargs="+", choices=["validation", "calibration", "test", "sealed"])
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    data.prepare()
    model = registry.default_model()
    if model is None:
        print("No trained model yet: run scripts/train.py cnn first.")
        return 1
    say = lambda text: print(f"  {text}", flush=True)
    if args.residuals:
        for split in args.residuals:
            correction.build_residual_table(model, split, say)
        return 0
    print(experiment2.run(model, args.folds, say))
    return 0


if __name__ == "__main__":
    sys.exit(main())
