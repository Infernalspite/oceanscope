"""Score several models on the same split and judge the gates."""

from aquadepth import baselines, data
from modelmatch import evaluate, report


def run(models: dict, split: str = "validation", references: bool = False, samples=None):
    """{name: (model, cubes)} scored against Argo. Returns the score tables and the profiles used."""
    samples = evaluate.argo_samples(split) if samples is None else samples
    predictors = {name: model.predictor(cubes) for name, (model, cubes) in models.items()}
    if references:
        predictors |= evaluate.references()
    tables = {}
    for name, predictor in predictors.items():
        accumulator, _ = evaluate.evaluate(predictor, samples)
        table = accumulator.table()
        if len(table):
            tables[name] = table
    return tables, samples


def value(tables: dict, name: str, metric: str = "rmse", depth: str = "50-200 m") -> float:
    table = tables[name]
    return float(table[(table.group == "all") & (table.depth == depth)][metric].iloc[0])


def saved_baselines(cubes, names=("climatology", "ridge")) -> dict:
    """{name: (model, cubes)} for the baselines that have been fitted."""
    found = {}
    for name in names:
        model = baselines.BASELINES[name]
        if name == "climatology":
            found[name] = (model(), cubes)
        elif model.path().exists():
            loaded = model.load()
            if data.statistics_changed(getattr(loaded, "fitted_on", None)):
                print(f"{name}: fitted with other input scaling; run scripts/baselines.py again", flush=True)
                continue
            # a saved model only fits cubes with the same number of inputs
            if name != "ridge" or loaded.weights.shape[1] == data.Cubes(cubes.years[-1:]).size + 1:
                found[name] = (loaded, data.Cubes(sorted(cubes.requested)))
    return found


def reconstruction_gate(tables: dict, name: str) -> tuple[bool, str]:
    """Phase 3: at 50-200 m, 10% below climatology and below ridge."""
    if "climatology" not in tables or "ridge" not in tables:
        return False, "cannot be judged: run scripts/baselines.py first"
    model, climatology, ridge = (value(tables, n) for n in (name, "climatology", "ridge"))
    gain = 100 * (1 - model / climatology)
    passed = model <= 0.9 * climatology and model < ridge
    text = (f"RMSE at 50-200 m: {name} {model:.3f} °C, climatology {climatology:.3f} °C, "
            f"ridge {ridge:.3f} °C. {gain:.1f}% below climatology. Gate {'PASSED' if passed else 'NOT passed'}.")
    return passed, text


def write_report(tables: dict, stem: str, title: str, notes: list[str]):
    return report.write(stem, title, tables, notes)
