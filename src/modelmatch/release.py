"""The release: a frozen set of models, its scores on the test years, and the sealed-year check.

Freezing records the exact files (by SHA-256) the released predictions are made from. The test years
are scored only while those files are unchanged. The sealed year is opened for one release only, so
that it stays a check and does not become another round of tuning.
"""

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import torch

from aquadepth import baselines, correction, data, extensions, registry, targets, uncertainty
from modelmatch import evaluate, experiment2, report
from oceandata.runner import ROOT

CONFIGS = ("model.yaml", "splits.yaml", "domain.yaml")
HEADLINE = "50-200 m"


class ReleaseError(RuntimeError):
    pass


def manifest_path() -> Path:
    return report.REPORTS / "release.json"


def sealed_path() -> Path:
    return report.REPORTS / "sealed_opened.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- what is released
def model_files() -> list[Path]:
    """Every file the released predictions are made from."""
    folder = baselines.MODELS
    if not (folder / "default.json").exists():
        raise ReleaseError("there is no default model yet: run scripts/experiments.py freeze")
    names = ["default.json", _json(folder / "default.json")["file"]]
    if (folder / "uncertainty.json").exists():
        names += ["uncertainty.json", *_json(folder / "uncertainty.json")["members"]]
    if (folder / "correction.json").exists():
        choice = _json(folder / "correction.json")
        names += ["correction.json", *([choice["file"]] if choice["method"] == "gnn" else [])]
    names += [model.path().name for model in baselines.BASELINES.values() if model.path().exists()]
    names += [extensions.model_file(n) for n in extensions.NAMES if (folder / extensions.model_file(n)).exists()]
    if (folder / "continuous.pt").exists():
        stored = torch.load(folder / "continuous.pt", map_location="cpu", weights_only=True)
        names += ["continuous.pt", stored["backbone"]]
    missing = [n for n in names if not (folder / n).exists()]
    if missing:
        raise ReleaseError(f"model files are missing: {', '.join(missing)}")
    return [folder / n for n in dict.fromkeys(names)]


def describe() -> dict:
    """The release as it is on disk now."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    statistics = {"temperature": data.statistics()["meta"]["fingerprint"]}
    statistics |= {n: targets.fingerprint(n) for n in extensions.NAMES if targets.stats_path(n).exists()}
    return {"date": str(date.today()), "commit": commit,
            "files": {p.name: sha256(p) for p in model_files()},
            "configs": {name: sha256(ROOT / "configs" / name) for name in CONFIGS},
            "statistics": statistics}


def identity(manifest: dict) -> str:
    parts = {key: manifest[key] for key in ("files", "configs", "statistics")}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def freeze() -> dict:
    manifest = describe()
    report.REPORTS.mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def verify() -> dict:
    """The frozen manifest, if the files on disk are still the ones it names."""
    if not manifest_path().exists():
        raise ReleaseError("nothing is frozen yet: run scripts/release.py freeze")
    frozen, now = _json(manifest_path()), describe()
    changed = []
    for group in ("files", "configs", "statistics"):
        names = set(frozen[group]) | set(now[group])
        changed += [f"{group}: {n}" for n in sorted(names) if frozen[group].get(n) != now[group].get(n)]
    if changed:
        raise ReleaseError("changed since the release was frozen: " + "; ".join(changed))
    return frozen


def open_sealed(manifest: dict, reproducing: bool = False) -> str:
    """Record that the sealed year is being read. Returns the name stem for its reports.

    A release other than the one that first opened it is refused, unless this is declared to be a
    reproduction, which is recorded too and written to separate files.
    """
    opening = {"release": identity(manifest), "date": str(date.today()), "commit": manifest["commit"]}
    path = sealed_path()
    record = _json(path) if path.exists() else {"openings": []}
    first = record["openings"][0] if record["openings"] else None
    if first and first["release"] != opening["release"] and not reproducing:
        raise ReleaseError(f"the sealed year was opened on {first['date']} with another release; scoring these "
                           "models there would not be a sealed check (a reproduction: --reproducing)")
    stem = "final_sealed" if not first or first["release"] == opening["release"] else "final_sealed_reproduction"
    record["openings"].append(opening | {"reproduction": stem.endswith("reproduction")})
    report.REPORTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return stem


# ---------------------------------------------------------------- scoring
def predictors_for(years: list[int]) -> dict:
    """The released model, the fitted baselines and the reference products."""
    model = registry.default_model()
    if model is None:
        raise ReleaseError("no model fitted to the current input statistics; train it first")
    plain = data.Cubes(years)
    found = {"aquadepth": model.predictor(model.cubes(years))}
    for name, baseline in baselines.BASELINES.items():
        if name == "climatology":
            found[name] = baseline().predictor(plain)
        elif baseline.path().exists():
            loaded = baseline.load()
            if not data.statistics_changed(getattr(loaded, "fitted_on", None)):
                found[name] = loaded.predictor(plain)
    return found | evaluate.references()


def _headline(tables: dict, metric: str = "rmse", depth: str = HEADLINE) -> dict:
    out = {}
    for name, table in tables.items():
        row = table[(table.group == "all") & (table.depth == depth)]
        if len(row):
            out[name] = float(row[metric].iloc[0])
    return out


def score(split: str, stem: str | None = None, log=print) -> Path:
    """Every table of one split, and a summary. Returns the summary's path."""
    stem = stem or f"final_{split}"
    samples = evaluate.argo_samples(split)
    if samples.empty:
        raise ReleaseError(f"no float profiles of the {split} years yet")
    years = sorted({int(y) for y in samples.year})
    model = registry.default_model()
    about = (f"Written {date.today()}. {len(samples):,} Argo profiles, {samples.day.min():%Y-%m-%d} to "
             f"{samples.day.max():%Y-%m-%d}. Default model: {model.variant}, seed {model.seed}.")
    lines = [f"# Released models, {split} years", "", about, ""]

    predictors = predictors_for(years)
    tables = {}
    for name, predictor in predictors.items():
        table = evaluate.evaluate(predictor, samples)[0].table()
        if len(table):
            tables[name] = table
        log(f"{name}: scored" if len(table) else f"{name}: no data for these days")
    notes = ["GLORYS assimilates Argo, so its row is a reference, not a fair competitor."]
    released = registry.default_model()
    notes += [f"Released model: {line}" for line in data.training_notes(released.settings.get("fitted_on"))]
    report.write(stem, f"Released models against Argo ({split})", tables, notes)
    rmse, skill = _headline(tables), _headline(tables, "skill")
    lines += [f"## Against Argo, {HEADLINE}", "", "| Model | RMSE (°C) | Skill against climatology |", "|---|---|---|"]
    lines += [f"| {n} | {v:.3f} | {skill.get(n, np.nan):.2f} |" for n, v in sorted(rmse.items(), key=lambda x: x[1])]

    days = data.Cubes(years).split_days(split)
    if len(days):
        grid = {n: evaluate.evaluate_grid(predictors[n], days).table() for n in ("aquadepth", "climatology")}
        report.write(f"{stem}_grid", f"Released model against the reanalysis ({split})", grid,
                     ["Every sea cell, every fifth day."])

    method = correction.load_choice()
    if method is not None:
        table = correction.build_residual_table(model, split, log)
        compared = experiment2.compare(correction.arrays(table),
                                       {"satellite only": None, "with float correction": method})
        report.write(f"{stem}_correction", f"Float correction on the scoring floats ({split})", compared,
                     ["Scored only on floats that no method may use."])
        corrected = _headline(compared, depth="0-1000 m")
        lines += ["", "## Float correction, scoring floats, 0-1000 m", ""]
        lines += [f"- {name}: {value:.3f} °C" for name, value in corrected.items()]

    calibrated = uncertainty.load()
    if calibrated is not None:
        found = uncertainty.at_floats(calibrated.method, samples)
        adjusted = uncertainty.apply(found, calibrated.calibration, calibrated.method.mode)
        cover = uncertainty.coverage_table(adjusted)
        cover.to_csv(report.REPORTS / f"{stem}_coverage.csv", index=False, float_format="%.4f")
        overall = float(cover.coverage.iloc[0])
        verdict = "met" if 0.85 <= overall <= 0.95 else "NOT met"
        covered = (f"90% intervals cover {100 * overall:.1f}% of {int(cover.n.iloc[0]):,} observations "
                   f"(accepted range 85-95%: {verdict}); mean width {cover.width.iloc[0]:.2f} °C.")
        lines += ["", "## Uncertainty", "", covered]

    found = {n: m for n in extensions.NAMES if (m := extensions.load(n)) is not None}
    if found:
        scored = {n: extensions.evaluate(n, m, split) for n, m in found.items()}
        extensions.write_report(scored, split, f"{stem}_extensions")
        lines += ["", f"Salinity and chlorophyll: `{stem}_extensions.md`."]

    path = report.REPORTS / f"{stem}_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
