"""Experiment 2: satellite only, against optimal interpolation, against the graph network.

Scored only on the scoring floats, which no method may use, and split by the distance to the nearest
correcting float.
"""

import numpy as np

from aquadepth import correction, data
from modelmatch import evaluate, metrics, report, tracking
from oceandata.domain import load_domain

BINS = ((0, 100, "a. within 100 km"), (100, 250, "b. 100-250 km"), (250, 500, "c. 250-500 km"),
        (500, 1e9, "d. over 500 km"))


def distance_labels(obs: dict, context: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if not len(context):
        return np.array(["e. no float nearby"] * len(targets))
    nearest = correction.distance_km(obs["lat"][targets], obs["lon"][targets], obs["lat"][context],
                                     obs["lon"][context]).min(axis=1)
    out = np.empty(len(targets), dtype=object)
    for low, high, name in BINS:
        out[(nearest >= low) & (nearest < high)] = name
    return out.astype(str)


def compare(obs: dict, methods: dict, days: np.ndarray | None = None) -> dict:
    """Score tables of each method on the scoring floats of a residual table."""
    cycle = data.statistics()["target_cycle"]
    domain = load_domain()
    accumulators = {name: metrics.Accumulator() for name in methods}
    for day in np.unique(obs["day"]) if days is None else days:
        targets = np.flatnonzero((obs["day"] == day) & obs["scoring"])
        if not len(targets):
            continue
        i = np.round((obs["lat"][targets] - domain.lat[0]) / 0.25).astype(int)
        j = np.round((obs["lon"][targets] - domain.lon[0]) / 0.25).astype(int)
        i, j = i.clip(0, domain.lat.size - 1), j.clip(0, domain.lon.size - 1)
        date = np.datetime64(int(day), "D")
        normal = data.evaluate_cycle(cycle, np.array([date]))[0][:, i, j].T
        base = obs["predicted"][targets]
        truth = normal + base + obs["residual"][targets]
        for name, method in methods.items():
            window = max(correction.window_of(m) for m in methods.values() if m is not None)
            own = correction.window_of(method) if method is not None else window
            context = correction.context_for(obs, int(day), own)
            change = correction.apply_method(method, obs, context, obs["lat"][targets], obs["lon"][targets],
                                             int(day), base)
            labels = {"distance": distance_labels(obs, correction.context_for(obs, int(day), window), targets)}
            accumulators[name].add_labelled(labels, normal + base + change, truth, normal)
    return {name: a.table() for name, a in accumulators.items()}


def run(model, folds: int = 3, log=print) -> str:
    """Train both corrections on cross-fitted residuals, compare on unseen 2021 floats, keep the best."""
    train = correction.cross_fitted_residuals(model, folds, log)
    if not len(train):
        raise RuntimeError("no training-period float profiles yet")
    correction.RESIDUALS.mkdir(parents=True, exist_ok=True)
    train.to_parquet(correction.RESIDUALS / f"{model.variant}_train.parquet", index=False)
    validation = correction.build_residual_table(model, "validation", log)
    if not len(validation):
        raise RuntimeError("no validation-year float profiles yet")
    obs_train = correction.arrays(train)
    log("tuning optimal interpolation")
    interpolation = correction.tune_interpolation(obs_train, np.unique(obs_train["day"]))
    log(f"optimal interpolation: {interpolation.parameters()}")
    graph = correction.GraphCorrection(seed=model.seed).fit(obs_train, log=log)
    graph.save()

    methods = {"satellite only": None, "optimal interpolation": interpolation, "graph network": graph}
    tables = compare(correction.arrays(validation), methods)
    scored = {name: float(t[(t.group == "all") & (t.depth == "0-1000 m")].rmse.iloc[0])
              for name, t in tables.items() if len(t)}
    best = min(scored, key=scored.get)
    correction.save_choice(methods[best])
    notes = [f"Base model: {model.variant}, seed {model.seed}.",
             (f"Correction learnt from {len(train):,} training-period profiles "
             f"({'cross-fitted, ' + str(folds) + ' folds' if folds else 'in-sample residuals'})."),
             "Scored only on floats that no method may use.",
             f"Optimal interpolation settings: {interpolation.parameters()}.",
             f"Best over 0-1000 m: **{best}**, now the default."]
    report.write("experiment2", "Experiment 2: does the float correction help?", tables, notes)
    for name, value in scored.items():
        tracking.log_run("experiment2", name.replace(" ", "_"), {"base": model.variant, "folds": folds},
                         {"rmse_all": value})
    return f"best correction: {best} ({', '.join(f'{k} {v:.3f}' for k, v in scored.items())} °C)"


def observed_residuals(split: str):
    """Profiles of a split in the shape the corrections use (for tests and the platform)."""
    return evaluate.argo_samples(split)
