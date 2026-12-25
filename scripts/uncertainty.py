"""Build the uncertainty methods, calibrate them and run Experiment 3.

  python scripts/uncertainty.py                  ensemble, dropout and quantiles of the model in use
  python scripts/uncertainty.py --family vit

Trains any member that does not exist yet (5 ensemble members, 1 dropout, 1 quantile network), so
the first run takes several times as long as one training run. Safe to stop and restart.
"""

import argparse
import sys
import warnings

from aquadepth import data, registry
from modelmatch import experiment3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=["cnn", "vit"], help="default: that of the model in use")
    parser.add_argument("--variant", help="name of the trained models to use as ensemble members")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    data.prepare()
    say = lambda text: print(f"  {text}", flush=True)
    in_use = registry.default_model()
    family = args.family or (in_use.name if in_use else "cnn")
    methods = experiment3.build_methods(family, args.variant, say)
    print(experiment3.run(methods, family, say))
    return 0


if __name__ == "__main__":
    sys.exit(main())
