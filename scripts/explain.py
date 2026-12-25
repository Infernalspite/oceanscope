"""Explain the default model on fixed test cases and explore its embedding.

  python scripts/explain.py                    all seeds of the default model that exist
  python scripts/explain.py --days 4
"""

import argparse
import sys
import warnings

from aquadepth import correction, data, registry
from explain import attention, consistency, embedding
from modelmatch import report
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask


def cell_of(lat: float, lon: float) -> tuple[int, int]:
    domain = load_domain()
    return int(abs(domain.lat - lat).argmin()), int(abs(domain.lon - lon).argmin())


def attention_figure(model, cubes, day, path) -> None:
    """Where the transformer drew information from, for each test place."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domain = load_domain()
    water = seafloor_mask()[0]
    figure, axes = plt.subplots(2, 3, figsize=(14, 6))
    for axis, (name, lat, lon) in zip(axes.flat, consistency.PLACES):
        shares = attention.basin_attention(model, cubes, day, *cell_of(lat, lon))
        shares[~water] = float("nan")
        axis.pcolormesh(domain.lon, domain.lat, shares)
        axis.plot(lon, lat, "rx")
        axis.set_title(name, fontsize=9)
    figure.suptitle(f"Attention on {day}: where information for the marked point was drawn from")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def float_lines(model, day) -> list[str]:
    """The floats the graph correction listened to at each test place."""
    method, table = correction.load_choice(), correction.stored_residuals(model)
    lines = []
    for name, lat, lon in consistency.PLACES:
        rows = attention.float_attention_at(model, method, table, day, *cell_of(lat, lon))[:3]
        if rows:
            lines.append(f"  - {name}: " + "; ".join(
                f"float {r['platform']} ({r['distance_km']:.0f} km, {r['age_days']} d, weight {r['weight']:.2f})"
                for r in rows))
    return [f"- Floats the graph network listened to on {day}:", *lines] if lines else []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=2)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    model = registry.default_model()
    if model is None:
        print("No trained model yet.")
        return 1
    models = [model]
    for seed in range(5):
        path = model.path(seed)
        if seed != model.seed and path.exists():
            models.append(registry.load(model.name, path.name))
    say = lambda text: print(f"  {text}", flush=True)
    table = consistency.run(models, args.days, log=say)
    year = data.load_splits()["validation"][0].year
    cubes = model.cubes([year])
    days = cubes.days(require_target=False)
    middle = days[len(days) // 2]
    notes = float_lines(model, middle)
    if model.name == "vit":
        found = embedding.explore(model, cubes, days[::3], report.REPORTS / "figures" / "embedding.png")
        found["table"].to_csv(report.REPORTS / "embedding.csv", index=False)
        attention_figure(model, cubes, middle, report.REPORTS / "figures" / "attention.png")
        notes += [(f"- Embedding spread explained by season {found['season']:.2f}, by IOD phase "
                  f"{found['iod']:.2f} (figures/embedding.png)"),
                  "- Transformer attention at the test places: figures/attention.png"]
    print(consistency.write_report(table, notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
