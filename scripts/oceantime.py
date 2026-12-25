"""Derived products, events, reports and the next-float analyses.

  python scripts/oceantime.py check                      derived products against Argo and INCOIS
  python scripts/oceantime.py report bay_of_bengal 2021-04-01 2021-06-30
  python scripts/oceantime.py storms --first 2021        list cyclones
  python scripts/oceantime.py cyclone 2021133N13071      one cyclone: change under its track
  python scripts/oceantime.py nextfloat 2021-05-15
  python scripts/oceantime.py denial                     what the floats are worth (needs a correction)

Everything is research support, not an operational advisory.
"""

import argparse
import sys
import warnings

import numpy as np

from api.fields import Fields
from aquadepth import correction, data, uncertainty
from modelmatch import evaluate as floats
from modelmatch import report
from oceananomaly import baseline as normal_statistics
from oceananomaly import heatwaves
from oceandata import profiles
from oceantime import check, cyclones, design, history, reports

say = lambda text: print(f"  {text}", flush=True)


def getter(fields: Fields, source: str, variable: str = "temperature"):
    return lambda day: fields.get(variable, source, day)


def check_products(fields: Fields, args) -> int:
    samples = floats.argo_samples(args.split)
    tables, notes = {}, []
    sources = ["glorys"] + (["aquadepth"] if fields.model() is not None else [])
    salinity = getter(fields, "glorys", "salinity")
    for source in sources:
        if len(samples):
            tables[f"Argo floats {args.split}, {source} fields"] = check.against_argo(getter(fields, source), samples,
                                                                                 salinity)
        months = np.arange(np.datetime64(f"{args.incois_from}-01"), np.datetime64("2019-04"))
        found = check.against_incois(getter(fields, source), months, salinity)
        if len(found):
            tables[f"INCOIS value-added, {source} fields"] = found
        else:
            notes.append(f"No overlap with the INCOIS value-added products for {source} yet.")
    if not tables:
        print("Nothing to compare: no float tables or INCOIS products are prepared.")
        return 1
    check.write_report(tables, notes)
    say("written reports/derived_products.md")
    return 0


def make_report(fields: Fields, args) -> int:
    share = None
    if (normal_statistics.FOLDER / "meta.json").exists():
        baseline = normal_statistics.Baseline()
        climatology = data.statistics()["target_cycle"]

        def share(day, mask):
            span = np.arange(day - 7, day + 8)
            series = [fields.get("temperature", args.source, d) for d in span]
            if any(s is None for s in series[:8]):
                return None
            surface = np.stack([np.full(mask.shape, np.nan) if s is None else s[0] for s in series])
            surface = surface - data.evaluate_cycle(climatology[:, 0], span)
            warm = baseline.at("warm", span)[:, 0]
            with np.errstate(invalid="ignore"):
                inside = heatwaves.events(surface > warm)[7]
            return float(inside[mask].mean())

    try:
        tracks = cyclones.db.read_cyclones()
    except FileNotFoundError:
        tracks = None
    folder = report.REPORTS / "regional" / f"{args.region}_{args.start}_{args.end}"
    path = reports.regional(args.region, args.start, args.end, getter(fields, args.source),
                            getter(fields, "climatology"), folder, getter(fields, "glorys", "salinity"), tracks, share)
    say(f"written {path.relative_to(report.REPORTS.parent)}")
    return 0


def list_storms(fields: Fields, args) -> int:
    print(cyclones.storms(first=args.first).to_string(index=False))
    return 0


def one_cyclone(fields: Fields, args) -> int:
    path = cyclones.track(args.sid)
    found = cyclones.impact(getter(fields, args.source), path)
    for key, value in found["summary"].items():
        say(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
    return 0 if found["summary"]["cells"] else 1


def next_float(fields: Fields, args) -> int:
    day = np.datetime64(args.day, "D")
    chosen = uncertainty.load()
    spread = None
    if chosen is not None:
        found = chosen.field(day)
        if found is not None:
            upper = (found["high"] - found["low"])[:11] / (2 * 1.645)
            spread = np.where(np.isfinite(upper[0]), np.nanmean(upper, axis=0), np.nan)
    if spread is None:
        say("no calibrated uncertainty for that day: using the training-years spread")
        spread = design.typical_error()
    table = profiles.load_profiles(("argo",), start=str(day - 10), end=str(day))
    result = design.next_float(spread, design.recent_floats(table, day))
    for n, point in enumerate(result["best"], 1):
        say(f"{n}. {point['lat']:.2f} N {point['lon']:.2f} E  (spread {point['uncertainty']:.2f} °C)")
    return 0


def denial(fields: Fields, args) -> int:
    model, method = fields.model(), correction.load_choice()
    if model is None or method is None:
        print("Needs a trained model and a chosen correction (scripts/correct.py).")
        return 1
    table = correction.stored_residuals(model)
    samples = floats.argo_samples(args.split, scoring_only=True)
    if not len(table) or not len(samples):
        print(f"No residuals or scoring floats for {args.split}.")
        return 1
    result = design.data_denial(model, method, table, samples, log=say)
    design.write_report(result, args.split)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("check")
    command.add_argument("--split", default="validation", choices=["validation", "calibration"])
    command.add_argument("--incois-from", default="2010")
    command.set_defaults(run=check_products)
    command = commands.add_parser("report")
    command.add_argument("region", choices=[history.ALL, *history.REGIONS])
    command.add_argument("start")
    command.add_argument("end")
    command.add_argument("--source", default="glorys")
    command.set_defaults(run=make_report)
    command = commands.add_parser("storms")
    command.add_argument("--first", type=int, default=2010)
    command.set_defaults(run=list_storms)
    command = commands.add_parser("cyclone")
    command.add_argument("sid")
    command.add_argument("--source", default="glorys")
    command.set_defaults(run=one_cyclone)
    command = commands.add_parser("nextfloat")
    command.add_argument("day")
    command.set_defaults(run=next_float)
    command = commands.add_parser("denial")
    command.add_argument("--split", default="validation", choices=["validation", "calibration"])
    command.set_defaults(run=denial)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-land slices
    return args.run(Fields(), args)


if __name__ == "__main__":
    sys.exit(main())
