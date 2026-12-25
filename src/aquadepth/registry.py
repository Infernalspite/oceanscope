"""Which trained model the platform uses.

`data/models/default.json` names it: {"family": "cnn", "file": "cnn_seed0.pt"}. The experiments of
Phase 5 write that file; until then the first trained network found is used.
"""

import json

from aquadepth import baselines


def families() -> dict:
    from aquadepth.train import GridModel

    found = {"cnn": GridModel}
    try:
        from aquadepth.hybrid import HybridModel

        found["vit"] = HybridModel
    except ImportError:
        pass
    return found


def load(family: str, file: str):
    return families()[family].load(baselines.MODELS / file)


def set_default(family: str, file: str) -> None:
    baselines.MODELS.mkdir(parents=True, exist_ok=True)
    (baselines.MODELS / "default.json").write_text(json.dumps({"family": family, "file": file}), encoding="utf-8")


def default_model():
    chosen = baselines.MODELS / "default.json"
    if chosen.exists():
        stored = json.loads(chosen.read_text(encoding="utf-8"))
        return load(stored["family"], stored["file"])
    for family in ("vit", "cnn"):
        if family not in families():
            continue
        path = families()[family](0).path()
        if path.exists():
            return families()[family].load(path)
    return None
