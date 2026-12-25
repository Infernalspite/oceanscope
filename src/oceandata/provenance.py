"""What is on disk: for every downloaded source its product, file count, size and the dates in the names.

Only folder names and counts are written; no local paths.
"""

import re
from datetime import date
from pathlib import Path

import yaml

from oceandata import nasa
from oceandata.runner import DATA, ROOT

# a year, a month or a day written without other digits around it
STAMP = re.compile(r"(?<!\d)((?:19|20)\d{2})(?:(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])?)?(?!\d)")


# sources that are not in products.yaml or the NASA list
OTHER = {
    "argo": "Argo GDAC float files", "argo_bgc": "Argo GDAC synthetic BGC files",
    "argo_recent": "Argo GDAC single profiles", "bathymetry": "NOAA ETOPO 2022",
    "dmi": "NOAA PSL Dipole Mode Index", "oni": "NOAA CPC Oceanic Nino Index",
    "ibtracs": "NOAA NCEI IBTrACS, North Indian", "smos": "NOAA CoastWatch noaacwSMOSsssDaily",
    "incois": "INCOIS ERDDAP grids and Indian floats", "insitu": "Copernicus Marine in-situ TAC",
    "glorys_native": "GLORYS12V1 at native resolution",
}


def stamps(text: str) -> list[str]:
    return ["-".join(part for part in match if part) for match in STAMP.findall(text)]


def datasets() -> dict[str, str]:
    """{source folder: product identifier} from the download configuration."""
    config = yaml.safe_load((ROOT / "configs" / "products.yaml").read_text(encoding="utf-8"))
    found = {name: p["dataset"] for name, p in (config["copernicus"] | config.get("static", {})).items()}
    for name, product in config.get("swath", {}).items():
        found[name] = ", ".join(sorted(d["dataset"] for d in product["datasets"].values()))
    found |= {name: short for name, (short, _, _) in nasa.SOURCES.items()} | OTHER
    return found


def folder_summary(folder: Path) -> dict | None:
    files, size, seen = 0, 0, []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix != ".part":
            files += 1
            size += path.stat().st_size
            seen += stamps(path.relative_to(folder).as_posix())
    if not files:
        return None
    return {"files": files, "gb": size / 1e9, "first": min(seen, default=""), "last": max(seen, default="")}


def table(data: Path = DATA) -> list[dict]:
    products = datasets()
    rows = []
    for area in ("raw", "grid025"):
        root = data / area
        if not root.exists():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            summary = folder_summary(folder)
            if summary:
                rows.append({"source": folder.name, "product": products.get(folder.name, "see docs/datasets.md")}
                            | summary)
    return sorted(rows, key=lambda r: r["source"])


def write(path: Path, data: Path = DATA) -> int:
    rows = table(data)
    about = (f"Counted {date.today()} from the download folders. Dates are those written in file and folder "
             "names (a multi-day block shows its ends); files without a date in the name, such as one file per "
             "float, leave them empty.")
    lines = ["# Data held", "", about, "", "| Source | Product | Files | Size (GB) | First | Last |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['source']} | {r['product']} | {r['files']:,} | {r['gb']:.2f} | {r['first']} | {r['last']} |"
              for r in rows]
    lines += ["", f"Total: {sum(r['files'] for r in rows):,} files, {sum(r['gb'] for r in rows):.1f} GB."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)
