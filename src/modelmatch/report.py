"""Markdown and CSV reports from the score tables of several predictors."""

from datetime import date
from pathlib import Path

import pandas as pd

from oceandata.runner import ROOT

REPORTS = ROOT / "reports"


def combine(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [table.assign(model=name) for name, table in tables.items() if len(table)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pivot(scores: pd.DataFrame, group: str, metric: str, models: list[str]) -> str:
    """One metric of one group: a row per depth, a column per model."""
    chosen = scores[scores.group == group]
    if chosen.empty:
        return ""
    wide = chosen.pivot(index="depth", columns="model", values=metric)
    order = [d for d in chosen.depth.drop_duplicates()]
    columns = [m for m in models if m in wide.columns]
    lines = ["| Depth | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for depth in order:
        values = ["" if pd.isna(wide.loc[depth, m]) else f"{wide.loc[depth, m]:.3f}" for m in columns]
        lines.append(f"| {depth} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def counts(scores: pd.DataFrame, models: list[str]) -> str:
    """Observations behind each column, since a reference may not cover every day."""
    lines = ["| Model | Values scored |", "|---|---|"]
    for model in models:
        chosen = scores[(scores.model == model) & (scores.group == "all") & (scores.depth == "0-1000 m")]
        if len(chosen):
            lines.append(f"| {model} | {int(chosen.n.iloc[0]):,} |")
    return "\n".join(lines)


def write(name: str, title: str, tables: dict[str, pd.DataFrame], notes: list[str],
          folder: Path | None = None) -> Path:
    """`reports/<name>.md` with the main tables and `<name>.csv` with every group and metric."""
    folder = folder or REPORTS
    folder.mkdir(parents=True, exist_ok=True)
    scores = combine(tables)
    models = list(tables)
    lines = [f"# {title}", "", f"Written {date.today()}. Every number: `{name}.csv`.", ""]
    lines += [f"- {note}" for note in notes] + [""]
    if scores.empty:
        lines.append("Nothing could be scored.")
    else:
        scores.to_csv(folder / f"{name}.csv", index=False, float_format="%.5f")
        lines += [counts(scores, models), ""]
        for metric, label in (("rmse", "RMSE (°C)"), ("bias", "Bias (°C)"),
                              ("anomaly_correlation", "Anomaly correlation"),
                              ("skill", "Skill against climatology")):
            lines += [f"## {label}, all observations", "", pivot(scores, "all", metric, models), ""]
        for kind, heading in (("region", "region"), ("season", "monsoon season"), ("year", "year"),
                              ("distance", "distance to the nearest correcting float")):
            groups = sorted(g for g in scores.group.unique() if g.startswith(f"{kind}:"))
            if groups:
                lines += [f"## RMSE (°C) by {heading}", ""]
                for group in groups:
                    lines += [f"### {group.split(':', 1)[1]}", "", pivot(scores, group, "rmse", models), ""]
    path = folder / f"{name}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
