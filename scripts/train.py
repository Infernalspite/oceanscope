"""Train an AquaDepth network and score it on the validation year.

  python scripts/train.py cnn                    one seed
  python scripts/train.py cnn --seeds 0 1 2
  python scripts/train.py cnn --lags 0 7 30      with history
  python scripts/train.py cnn --no-fit           score the saved model again
  python scripts/train.py cnn --average cnn_seed0 cnn_seed1
                                                 score saved models and the mean of their estimates

Stopping is safe: run the same command again and it resumes from the last epoch.
"""

import argparse
import sys
import warnings

from aquadepth import baselines, data, uncertainty
from aquadepth.train import GridModel
from modelmatch import compare, evaluate, tracking

MODELS = {"cnn": GridModel}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--lags", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--variant", help="name for a model with other settings or inputs")
    parser.add_argument("--channels", nargs="+", help="use only these input channels")
    parser.add_argument("--no-fit", action="store_true")
    parser.add_argument("--average", nargs="+", metavar="NAME",
                        help="saved models, for example cnn_seed0, to score together with their mean")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    overrides = {k: v for k, v in (("lags", args.lags), ("epochs", args.epochs)) if v is not None}
    family = MODELS[args.model]
    stem = args.variant or args.model
    saved = args.average or ([f"{stem}_seed{seed}" for seed in args.seeds] if args.no_fit else [])
    if not saved:  # scoring a saved model again must not move the scaling under it
        data.prepare()

    models = {}
    for name in saved:
        model = family.load(baselines.MODELS / f"{name}.pt")
        if data.statistics_changed(model.settings.get("fitted_on")):
            print(f"{name} was fitted with other input scaling; train it again (without --no-fit).")
            return 1
        models[name] = model
    for seed in [] if saved else args.seeds:
        model = family(seed, args.variant, **overrides)
        lags = tuple(model.settings["lags"])
        train = data.Cubes(data.training_years(), args.channels, lags)
        validation = data.Cubes([data.load_splits()["validation"][0].year], args.channels, lags)
        days = train.split_days("train")
        if not len(days):
            print("No training days yet. Is the download far enough? Run scripts/prepare.py first.")
            return 1
        print(f"{model.variant} seed {seed}: {len(days)} training days, {train.size} input maps", flush=True)
        model.fit(train, days, (validation, validation.split_days("validation")),
                  log=lambda text: print(f"  {text}", flush=True))
        models[f"{model.variant}_seed{seed}"] = model

    samples = evaluate.argo_samples("validation")
    if samples.empty:
        print("Trained, but there are no validation profiles yet (run scripts/prepare.py after the floats).")
        return 0
    years = sorted(set(samples.year))
    notes, scored, logged = [], {}, {}
    for name, model in models.items():
        notes += [f"{name}: {line}" for line in data.training_notes(model.settings.get("fitted_on"))]
        checked = [e for e in model.history if "val_rmse" in e]
        if checked:
            best = min(checked, key=lambda e: e["val_rmse"])["epoch"]
            notes.append(f"{name}: weights of epoch {best} of {model.settings['epochs']}.")
        scored[name] = (model, model.cubes(years))
        logged[name] = {"seed": model.seed, **model.settings, "channels": model.channels}
    if args.average:
        if len({(tuple(m.channels), tuple(m.settings["lags"])) for m in models.values()}) > 1:
            print("Models with different inputs cannot be averaged.")
            return 1
        stem = args.variant or f"{args.model}_average"
        mean = uncertainty.Ensemble(list(models.values()))
        scored[stem] = (mean, mean.cubes(years))
        logged[stem] = {"members": list(models)}
        notes.append(f"{stem}: the mean of the estimates of {', '.join(models)}.")

    cubes = data.Cubes(years)
    tables, samples = compare.run(compare.saved_baselines(cubes) | scored, samples=samples, references=True)
    for name in scored:
        _, verdict = compare.reconstruction_gate(tables, name)
        notes.append(verdict)
        print(verdict, flush=True)
        tracking.log_run(args.model, name, logged[name],
                         {"rmse_50_200": compare.value(tables, name),
                          "rmse_all": compare.value(tables, name, depth="0-1000 m")})
    notes.append(f"{len(samples):,} Argo profiles of the validation year. GLORYS assimilates Argo.")
    path = compare.write_report(tables, stem, f"AquaDepth {stem} on the validation year", notes)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
