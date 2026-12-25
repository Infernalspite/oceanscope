"""Train and check the Phase 12 extensions.

  python scripts/extensions.py salinity        salinity from the same satellite inputs, vs Argo
  python scripts/extensions.py chlorophyll     chlorophyll (surface and below), vs BGC-Argo
  python scripts/extensions.py continuous      temperature at any depth, checked by leaving a level out
"""

import argparse
import sys
import warnings

from aquadepth import continuous, data, extensions, registry
from modelmatch import report
from modelmatch.splits import load_splits

say = lambda text: print(f"  {text}", flush=True)


def quantity(name: str, retrain: bool) -> int:
    model = (None if retrain else extensions.load(name)) or extensions.train(name, say)
    tables = {}
    for other in extensions.NAMES:
        found = model if other == name else extensions.load(other)
        if found is not None:
            tables[other] = extensions.evaluate(other, found)
    extensions.write_report(tables, "validation")
    say("written reports/extensions.md")
    return 0


def depths(level: int) -> int:
    backbone = registry.default_model()
    if backbone is None:
        print("No trained model yet.")
        return 1
    years = load_splits()["train"]
    cubes = backbone.cubes(list(range(years[0].year, years[1].year + 1)))
    check_cubes = backbone.cubes([load_splits()["validation"][0].year])
    days = check_cubes.split_days("validation")[::10]
    held = continuous.Continuous(backbone, held_out=level).fit(cubes, cubes.days(), log=say)
    result = held.check(check_cubes, days, level)
    say(f"at {level} m, left out of training: decoder {result['decoder']:.3f} °C, straight line "
        f"{result['linear']:.3f} °C")
    continuous.Continuous(backbone).fit(cubes, cubes.days(), log=say).save()
    better = result["decoder"] <= result["linear"]
    lines = ["# Temperature at any depth", "",
             f"Left out of training and judged on {len(days)} validation days at {level} m against the reanalysis:",
             "", f"- depth decoder: {result['decoder']:.3f} °C",
             f"- straight line between neighbours: {result['linear']:.3f} °C", "",
             "The decoder does " + ("at least as well as" if better else "**worse than**") + " a straight line."]
    report.REPORTS.mkdir(exist_ok=True)
    (report.REPORTS / "continuous_depth.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("extension", choices=[*extensions.NAMES, "continuous"])
    parser.add_argument("--level", type=int, default=75, help="level left out for the continuous-depth check")
    parser.add_argument("--retrain", action="store_true", help="train again even if a model exists")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    data.prepare(log=say)
    return depths(args.level) if args.extension == "continuous" else quantity(args.extension, args.retrain)


if __name__ == "__main__":
    sys.exit(main())
