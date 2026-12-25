"""OPeNDAP (DAP2) access to every layer, so that netCDF tools can read the service directly.

    netCDF4.Dataset("http://127.0.0.1:8000/dap/temperature_glorys")

Each layer is one dataset with time, depth (where it has one), lat and lon. Only the days asked for
are read. Constraints are projections with [start:stride:stop] subsets.
"""

import re
from urllib.parse import unquote

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response

from api.fields import BY_KEY, Fields
from oceandata.domain import load_domain
from oceantime import NOTICE
from oceantime.download import CF

FILL = -999.0
MAX_DAYS = 100  # in one request
EPOCH = np.datetime64("1950-01-01")
SLICE = re.compile(r"\[(\d+)(?::(\d+))?(?::(\d+))?\]")
HEADERS = {"XDODS-Server": "dods/3.2"}


def dataset_name(variable: str, source: str) -> str:
    return f"{variable}_{source}"


class Dataset:
    def __init__(self, fields: Fields, name: str):
        found = next((k for k in BY_KEY if dataset_name(*k) == name), None)
        if found is None:
            raise HTTPException(404, f"no dataset {name}")
        self.fields, self.name = fields, name
        self.variable, self.source = found
        self.layer = BY_KEY[found]
        self.days = np.unique(fields.days(*found))
        if not self.days.size:
            raise HTTPException(404, f"{name} has no data yet")
        domain = load_domain()
        self.axes = {"time": (self.days - EPOCH).astype("float64")}
        if self.layer.has_depth:
            self.axes["depth"] = np.asarray(domain.depths_m, "float32")
        self.axes["lat"] = domain.lat.astype("float32")
        self.axes["lon"] = domain.lon.astype("float32")

    def dimensions(self, variable: str) -> list[str]:
        if variable == self.variable:
            return list(self.axes)
        if variable in self.axes:
            return [variable]
        raise HTTPException(400, f"no variable {variable} in {self.name}")

    def projection(self, constraint: str) -> list[tuple[str, list[range]]]:
        """[(variable, index range per dimension)] in the order asked for; everything if empty."""
        if "&" in constraint:
            raise HTTPException(400, "selection clauses are not supported; use index subsets")
        names = [p for p in constraint.split(",") if p] or [*self.axes, self.variable]
        out = []
        for part in names:
            name = part.split("[")[0].split(".")[-1]
            dims = self.dimensions(name)
            found = SLICE.findall(part)
            if found and len(found) != len(dims):
                raise HTTPException(400, f"{name} has {len(dims)} dimensions")
            ranges = []
            for k, dim in enumerate(dims):
                size = len(self.axes[dim])
                if not found:
                    ranges.append(range(size))
                    continue
                first, second, third = found[k]
                start = int(first)
                stride, stop = (1, start) if not second else (1, int(second)) if not third else (int(second), int(third))
                if not (0 <= start <= stop < size) or stride < 1:
                    raise HTTPException(400, f"subset outside {dim} (0..{size - 1})")
                ranges.append(range(start, stop + 1, stride))
            out.append((name, ranges))
        return out

    def kind(self, variable: str) -> str:
        return "Float64" if variable == "time" else "Float32"

    def dds(self, wanted: list[tuple[str, list[range]]]) -> str:
        lines = ["Dataset {"]
        for name, ranges in wanted:
            shape = "".join(f"[{d} = {len(r)}]" for d, r in zip(self.dimensions(name), ranges))
            lines.append(f"    {self.kind(name)} {name}{shape};")
        lines.append(f"}} {self.name};")
        return "\n".join(lines) + "\n"

    def das(self) -> str:
        standard = CF.get(self.variable, (None, self.layer.units))[0]
        attributes = {
            "time": {"units": "days since 1950-01-01", "standard_name": "time", "axis": "T"},
            "depth": {"units": "m", "standard_name": "depth", "positive": "down", "axis": "Z"},
            "lat": {"units": "degrees_north", "standard_name": "latitude", "axis": "Y"},
            "lon": {"units": "degrees_east", "standard_name": "longitude", "axis": "X"},
            self.variable: {"units": CF.get(self.variable, (None, self.layer.units))[1],
                            "long_name": self.layer.label} | ({"standard_name": standard} if standard else {}),
            "NC_GLOBAL": {"Conventions": "CF-1.8", "title": f"OceanScope {self.layer.label}", "comment": NOTICE},
        }
        lines = ["Attributes {"]
        for name, values in attributes.items():
            if name in self.axes or name in (self.variable, "NC_GLOBAL"):
                lines.append(f"    {name} {{")
                lines += [f'        String {k} "{str(v).replace(chr(34), chr(39))}";' for k, v in values.items()]
                if name == self.variable:
                    lines += [f"        Float32 _FillValue {FILL};", f"        Float32 missing_value {FILL};"]
                lines.append("    }")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def values(self, name: str, ranges: list[range]) -> np.ndarray:
        if name != self.variable:
            return self.axes[name][list(ranges[0])]
        times = ranges[0]
        if len(times) > MAX_DAYS:
            raise HTTPException(413, f"at most {MAX_DAYS} days in one request")
        rest = np.ix_(*[list(r) for r in ranges[1:]])
        shape = tuple(len(r) for r in ranges[1:])
        out = np.full((len(times), *shape), FILL, "float32")
        for k, index in enumerate(times):
            field = self.fields.get(self.variable, self.source, self.days[index])
            if field is not None:
                out[k] = np.nan_to_num(field[rest], nan=FILL)
        return out

    def dods(self, wanted: list[tuple[str, list[range]]]) -> bytes:
        parts = [self.dds(wanted).encode(), b"\nData:\n"]
        for name, ranges in wanted:
            values = self.values(name, ranges)
            count = np.array([values.size, values.size], ">u4")
            parts += [count.tobytes(), values.astype(">f8" if name == "time" else ">f4").tobytes()]
        return b"".join(parts)


def router(fields: Fields) -> APIRouter:
    routes = APIRouter()

    @routes.get("/dap")
    def catalogue():
        return [{"name": dataset_name(v, s), "label": layer.label, "url": f"/dap/{dataset_name(v, s)}"}
                for (v, s), layer in BY_KEY.items() if fields.days(v, s).size]

    @routes.get("/dap/{target}")
    def access(target: str, request: Request):
        name, _, kind = target.rpartition(".")
        if kind not in ("dds", "das", "dods", "ascii"):
            raise HTTPException(400, "ask for .dds, .das or .dods")
        ds = Dataset(fields, name)
        if kind == "das":
            return PlainTextResponse(ds.das(), headers=HEADERS | {"Content-Description": "dods-das"})
        wanted = ds.projection(unquote(request.url.query))
        if kind == "dds":
            return PlainTextResponse(ds.dds(wanted), headers=HEADERS | {"Content-Description": "dods-dds"})
        if kind == "ascii":
            text = ds.dds(wanted) + "---------------------------------------------\n"
            for variable, ranges in wanted:
                text += f"{variable}\n" + np.array2string(ds.values(variable, ranges).ravel(), threshold=10**6,
                                                          separator=", ") + "\n\n"
            return PlainTextResponse(text, headers=HEADERS)
        return Response(ds.dods(wanted), media_type="application/octet-stream",
                        headers=HEADERS | {"Content-Description": "dods-data"})

    return routes
