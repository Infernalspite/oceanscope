"""Fit the anomaly detectors on the training years and compare them on observed events.

  python scripts/anomaly.py                    baseline, detectors and the comparison on 2021
  python scripts/anomaly.py --keep-baseline    reuse the stored day-of-year statistics
"""

import argparse
import sys
import warnings

import numpy as np

from aquadepth import data, registry
from modelmatch import evaluate as floats
from modelmatch.splits import load_splits
from oceananomaly import analysis, baseline, evaluate, series
from oceananomaly.detectors import all_detectors
from oceandata import incois


def training_series(year: int):
    return data.year_days(year), baseline.reanalysis_year(year)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=["validation", "calibration"])
    parser.add_argument("--keep-baseline", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-land slices
    say = lambda text: print(f"  {text}", flush=True)

    data.prepare(log=say)
    years = [y for y in data.training_years() if y in data.cached_years()]
    stored = baseline.FOLDER / "meta.json"
    normal = baseline.Baseline() if args.keep_baseline and stored.exists() else baseline.build(years, log=say)
    detectors = all_detectors()
    for detector in detectors.values():
        detector.fit(normal, years, training_series, log=say)
        detector.save(baseline.FOLDER)

    first, last = load_splits()[args.split]
    samples = floats.argo_samples(args.split)
    if not len(samples):
        print(f"No float profiles for {args.split}; detectors are fitted but not compared.")
        return 1
    samples = samples.assign(day=samples.day.to_numpy().astype("datetime64[D]"))
    tables = {"Argo floats, detectors on GLORYS": evaluate.compare(detectors, series.reanalysis, normal,
                                                                  samples, say)}
    model = registry.default_model()
    if model is not None:
        tables["Argo floats, detectors on AquaDepth"] = evaluate.compare(
            detectors, series.reconstruction(model), normal, samples, say)
    found = incois.temperature()
    notes = []
    if found is None:
        notes.append("INCOIS gridded Argo has not been downloaded yet, so that comparison is missing.")
    else:
        name, grid = found
        days = np.arange(np.datetime64(first), np.datetime64(last) + 1)
        table = evaluate.compare_incois(detectors, series.reanalysis, normal, grid, days, say)
        if len(table):
            tables[f"INCOIS gridded Argo ({name}), detectors on GLORYS"] = table
        else:
            notes.append(f"{name} has no months in the {args.split} period.")

    ranking = next(iter(tables.values()))
    served = tables.get("Argo floats, detectors on AquaDepth", ranking)
    best = served[served.events_of == "any"].sort_values(["auc", "csi"], ascending=False).iloc[0].detector
    analysis.choose(best)
    evaluate.write_report(tables, best, notes)
    print(f"default detector: {best}; report in reports/anomalies.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
