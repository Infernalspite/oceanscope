"""Fit the baselines on the training years and regenerate the baseline table.

  python scripts/baselines.py                        fit, then score on 2021 Argo
  python scripts/baselines.py --no-fit               score the saved models again
  python scripts/baselines.py --split test --no-fit

Run `python scripts/prepare.py` first.
"""

import argparse
import sys
import warnings

from aquadepth import baselines, data
from modelmatch import evaluate, report, tracking


def summary(table, depth="50-200 m") -> dict:
    row = table[(table.group == "all") & (table.depth == depth)]
    return {} if row.empty else {f"{key}_{depth}".replace(" ", ""): float(row.iloc[0][key])
                                 for key in ("rmse", "bias", "skill")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=["validation", "calibration", "test", "sealed"])
    parser.add_argument("--models", nargs="+", default=list(baselines.BASELINES))
    parser.add_argument("--no-fit", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    notes = []
    models = {}
    if args.no_fit:
        for name in args.models:
            models[name] = baselines.BASELINES[name].load()
    else:
        train = data.Cubes(data.training_years())
        days = train.split_days("train")
        if not len(days):
            print("No training days yet. Is the download far enough? Run scripts/prepare.py first.")
            return 1
        about = train.describe()
        notes.append(f"Fitted on {len(days)} training days ({days[0]} to {days[-1]}).")
        full = data.load_splits()["train"]
        have, wanted = len(days), (full[1] - full[0]).days + 1
        if have < 0.95 * wanted:
            notes.append(f"**Preliminary:** only {have} of the {wanted} days of the training period "
                         f"({full[0]} to {full[1]}) have data so far.")
        if about["unavailable"]:
            notes.append(f"Inputs with no training data yet: {', '.join(about['unavailable'])}.")
        for name in args.models:
            print(f"fitting {name} on {len(days)} days", flush=True)
            models[name] = baselines.BASELINES[name]().fit(train, days)
            models[name].save()

    samples = evaluate.argo_samples(args.split)
    if samples.empty:
        print(f"No Argo profiles for the {args.split} split. Run scripts/prepare.py after the float download.")
        return 1
    years = sorted(set(samples.year))
    cubes = data.Cubes(years)
    notes.append(f"Scored against {len(samples):,} profiles from {samples.platform.nunique()} Argo floats "
                 f"of the {args.split} split "
                 f"({samples.day.min():%Y-%m-%d} to {samples.day.max():%Y-%m-%d}).")

    predictors = {name: model.predictor(cubes) for name, model in models.items()} | evaluate.references()
    tables, grid_tables = {}, {}
    days = cubes.split_days(args.split)
    for name, predictor in predictors.items():
        accumulator, _ = evaluate.evaluate(predictor, samples)
        table = accumulator.table()
        if table.empty:
            notes.append(f"{name}: no data for these days, not scored.")
            continue
        tables[name] = table
        if name != "glorys" and len(days):
            grid_tables[name] = evaluate.evaluate_grid(predictor, days).table()
        print(f"{name}: {summary(table)}", flush=True)
        if name in models:
            tracking.log_run("baselines", f"{name}-{args.split}", {"model": name, "split": args.split},
                             summary(table) | summary(table, "0-1000 m"))

    suffix = "" if args.split == "validation" else f"_{args.split}"
    notes.append("GLORYS assimilates Argo, so its row is a reference, not a fair competitor.")
    path = report.write(f"baselines{suffix}", f"Baselines against Argo ({args.split})", tables, notes)
    if grid_tables:
        report.write(f"baselines_grid{suffix}", f"Baselines against the reanalysis ({args.split})",
                     grid_tables, ["Every sea cell, every fifth day."])
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
