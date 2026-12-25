"""Do the explanations hold up? Compare methods and seeds on fixed test cases (the Phase 8 gate)."""

from datetime import date

import numpy as np
import pandas as pd

from aquadepth import data
from explain.attribution import Point, explain
from modelmatch import report
from oceandata.domain import load_domain

# (name, latitude, longitude): open water of both demonstration seas
PLACES = (("central Arabian Sea", 15.0, 65.0), ("western Arabian Sea", 11.0, 55.0),
          ("northern Arabian Sea", 21.0, 63.0), ("central Bay of Bengal", 15.0, 88.0),
          ("northern Bay of Bengal", 19.0, 89.0), ("southern Bay of Bengal", 9.0, 86.0))
DEPTHS = (50, 100, 200)
AGREE = 0.6  # rank correlation above which two explanations are said to agree


def mean_of(values) -> float:
    """Mean of the values that exist, NaN when there are none."""
    found = np.asarray(values, "float64")
    found = found[np.isfinite(found)]
    return float(found.mean()) if found.size else float("nan")


def rank_agreement(a: dict, b: dict) -> float:
    """Spearman correlation of the sizes of the attributions."""
    names = [n for n in a if abs(a[n]) > 0 or abs(b[n]) > 0]
    if len(names) < 3:
        return float("nan")
    frame = pd.DataFrame({"a": [abs(a[n]) for n in names], "b": [abs(b[n]) for n in names]})
    return float(frame.a.rank().corr(frame.b.rank()))


def cases(cubes: data.Cubes, days: int = 2, places=PLACES, depths=DEPTHS) -> list[dict]:
    domain = load_domain()
    available = cubes.days(require_target=False)
    chosen = available[(np.linspace(0.1, 0.9, days) * (len(available) - 1)).astype(int)]
    out = []
    for name, lat, lon in places:
        i = int(np.clip(np.round((lat - domain.lat[0]) / 0.25), 0, domain.lat.size - 1))
        j = int(np.clip(np.round((lon - domain.lon[0]) / 0.25), 0, domain.lon.size - 1))
        for day in chosen:
            for depth in depths:
                out.append({"place": name, "i": i, "j": j, "day": day, "depth": depth})
    return out


def run(models: list, days: int = 2, places=PLACES, depths=DEPTHS, log=print) -> pd.DataFrame:
    """One row per case and seed, with the agreement between the two methods; then across seeds."""
    domain = load_domain()
    rows, answers = [], {}
    year = [data.load_splits()["validation"][0].year]
    for model in models:
        cubes = model.cubes(year)
        for case in cases(cubes, days, places, depths):
            point = Point(model, cubes, case["day"], case["i"], case["j"], domain.depths_m.index(case["depth"]))
            found = explain(point)
            key = (case["place"], str(case["day"]), case["depth"])
            answers.setdefault(key, []).append(found)
            top = max(found["shap"], key=lambda n: abs(found["shap"][n]))
            rows.append({**case, "seed": model.seed, "anomaly": found["anomaly"], "top_variable": top,
                         "methods_agree": rank_agreement(found["shap"], found["integrated_gradients"])})
        log(f"seed {model.seed}: explained")
    table = pd.DataFrame(rows)
    between = {key: mean_of([rank_agreement(a["shap"], b["shap"])
                             for x, a in enumerate(found) for b in found[x + 1:]])
               for key, found in answers.items() if len(found) > 1}
    table["seeds_agree"] = [between.get((r.place, str(r.day), r.depth), np.nan) for r in table.itertuples()]
    return table


def verdict_of(methods: float, seeds: float) -> str:
    if np.isnan(methods):
        return "not assessable: fewer than three inputs carried data"
    if methods < AGREE or seeds < AGREE:
        return "NOT consistent: the disagreement is listed below"
    return "consistent" if not np.isnan(seeds) else "consistent between methods; only one seed, seeds not compared"


def write_report(table: pd.DataFrame, extra: list[str] | None = None) -> str:
    methods, seeds = mean_of(table.methods_agree), mean_of(table.seeds_agree)
    verdict = verdict_of(methods, seeds)
    number = lambda v: "not compared" if np.isnan(v) else f"{v:.2f}"
    lines = ["# Explanations: are they consistent?", "", f"Written {date.today()}.", "",
             f"- Rank agreement between SHAP and integrated gradients: {number(methods)}",
             f"- Rank agreement between seeds (SHAP): {number(seeds)}",
             f"- Verdict at {AGREE}: **{verdict}**", *(extra or []), "",
             "Attention shows where information was drawn from, not what was done with it.", "",
             "## Most important variable per case", "",
             "| Place | Depth (m) | Day | Seed | Anomaly (°C) | Top variable | Methods agree | Seeds agree |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.place} | {r.depth} | {r.day} | {r.seed} | {r.anomaly:+.2f} | {r.top_variable} "
              f"| {number(r.methods_agree)} | {number(r.seeds_agree)} |" for r in table.itertuples()]
    weak = table[(table.methods_agree < AGREE) | (table.seeds_agree < AGREE)]
    if len(weak):
        lines += ["", "## Where they disagree", "",
                  f"{len(weak)} of {len(table)} cases are below {AGREE}. By depth: "
                  + ", ".join(f"{d} m: {n}" for d, n in weak.depth.value_counts().sort_index().items())
                  + ". By place: "
                  + ", ".join(f"{p}: {n}" for p, n in weak.place.value_counts().items()) + "."]
    folder = report.REPORTS
    folder.mkdir(exist_ok=True)
    (folder / "explanations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table.to_csv(folder / "explanations.csv", index=False)
    return verdict
