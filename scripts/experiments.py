"""Run the research experiments. Safe to stop and restart.

  python scripts/experiments.py exp1              CNN vs CNN-ViT vs pretrained, 3 seeds
  python scripts/experiments.py inputs            OSTIA/MUR, SMOS/SMAP, CCMP/ASCAT, removals, history
  python scripts/experiments.py conditioning      with and without monsoon, ONI and IOD
  python scripts/experiments.py physics
  python scripts/experiments.py finetune          adjust the best model to training floats
  python scripts/experiments.py freeze            make the best validated model the default
"""

import argparse
import sys
import warnings

from aquadepth import data
from modelmatch import experiments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=["exp1", "inputs", "conditioning", "physics", "finetune", "freeze",
                                          "report"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--family", choices=["cnn", "vit"], default="cnn")
    parser.add_argument("--only", nargs="+", help="input studies to run")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    if args.study not in ("freeze", "report"):
        data.prepare()
    say = lambda text: print(f"  {text}", flush=True)
    options = {"log": say}
    if args.epochs:
        options["overrides"] = {"epochs": args.epochs}
    seeds = {"seeds": args.seeds} if args.seeds else {}
    if args.study == "exp1":
        experiments.experiment_1(**seeds, **options)
    elif args.study == "inputs":
        experiments.input_studies(args.family, only=args.only, **seeds, **options)
    elif args.study == "conditioning":
        experiments.conditioning(**seeds, log=say)
    elif args.study == "physics":
        experiments.physics_study(args.family, **seeds, **options)
    elif args.study == "finetune":
        experiments.finetune_study(log=say)
    elif args.study == "freeze":
        print(experiments.freeze())
    experiments.write_report()
    print("wrote reports/experiments.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
