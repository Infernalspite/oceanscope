"""In-situ profiles for the map overlays and the profile charts."""

import numpy as np
import pandas as pd

from oceandata import profiles

KINDS = {
    "argo": ("argo",), "incois_floats": ("incois_floats",), "ctd": ("ct", "bo", "xb", "sm", "ml", "xx", "tx"),
    "glider": ("gl",), "mooring": ("mo",),
}


class Observations:
    def __init__(self):
        self._tables: dict[str, tuple[float, pd.DataFrame]] = {}

    def _table(self, name: str) -> pd.DataFrame | None:
        path = profiles.PROFILES / f"{name}.parquet"
        if not path.exists():
            return None
        modified = path.stat().st_mtime
        if name not in self._tables or self._tables[name][0] != modified:
            self._tables[name] = (modified, pd.read_parquet(path))
        return self._tables[name][1]

    def near(self, day: str, days: int = 5, kinds: tuple = ("argo",), limit: int = 2000) -> list[dict]:
        """Profiles within `days` of a day, newest first."""
        middle = pd.Timestamp(day)
        first, last = middle - pd.Timedelta(days=days), middle + pd.Timedelta(days=days + 1)
        out = []
        for kind in kinds:
            for name in KINDS.get(kind, ()):
                table = self._table(name)
                if table is None:
                    continue
                chosen = table[(table.time >= first) & (table.time < last)]
                chosen = chosen.sort_values("time", ascending=False).head(limit)
                out += [{"kind": kind, "table": name, "platform": r.platform, "cycle": int(r.cycle),
                         "time": r.time.isoformat(), "lat": float(r.lat), "lon": float(r.lon),
                         "max_depth": float(r.max_depth)} for r in chosen.itertuples()]
        return out[:limit]

    def profile(self, table_name: str, platform: str, cycle: int) -> dict | None:
        table = self._table(table_name)
        if table is None:
            return None
        chosen = table[(table.platform == platform) & (table.cycle == cycle)]
        if chosen.empty:
            return None
        row = chosen.iloc[0]
        clean = lambda values: [None if not np.isfinite(v) else round(float(v), 3) for v in values]
        return {"platform": platform, "cycle": cycle, "time": row.time.isoformat(), "lat": float(row.lat),
                "lon": float(row.lon), "region": row.region, "depths": list(profiles.depths()),
                "temperature": clean(row[f"t{z}"] for z in profiles.depths()),
                "salinity": clean(row[f"s{z}"] for z in profiles.depths())}

    def bgc(self, platform: str, cycle: int) -> dict | None:
        table = self._table("bgc")
        if table is None:
            return None
        chosen = table[(table.platform == platform) & (table.cycle == cycle)]
        if chosen.empty:
            return None
        row = chosen.iloc[0]
        out = {"depths": list(profiles.depths())}
        for short in profiles.BGC_NAMES.values():
            out[short] = [None if not np.isfinite(row[f"{short}{z}"]) else round(float(row[f"{short}{z}"]), 4)
                          for z in profiles.depths()]
        return out
