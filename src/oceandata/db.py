"""The PostGIS side: observations with positions, cyclone tracks and coverage, for the API.

Connection settings come from `.env` (never committed). The program reads the password; it is not
printed or logged anywhere.
"""

import pandas as pd
from dotenv import dotenv_values

from oceandata.profiles import PROFILES, depths
from oceandata.runner import DATA, ROOT


def connect():
    import psycopg

    env = dotenv_values(ROOT / ".env")
    return psycopg.connect(
        host="127.0.0.1", port=int(env.get("POSTGRES_PORT") or 5433), dbname="oceanscope",
        user="oceanscope", password=env["POSTGRES_PASSWORD"], connect_timeout=10,
    )


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE IF NOT EXISTS profiles (
    id bigserial PRIMARY KEY,
    source text NOT NULL, platform text NOT NULL, cycle integer, time timestamp NOT NULL,
    lat double precision, lon double precision, mode text, region text, scoring boolean,
    max_depth real, temperature real[], salinity real[],
    geom geography(Point, 4326)
);
CREATE TABLE IF NOT EXISTS cyclones (
    sid text NOT NULL, name text, season integer, time timestamp NOT NULL,
    lat double precision, lon double precision, wind_kt real, pressure_hpa real, basin text,
    geom geography(Point, 4326)
);
"""
INDEXES = """
CREATE INDEX IF NOT EXISTS profiles_time ON profiles (time);
CREATE INDEX IF NOT EXISTS profiles_geom ON profiles USING gist (geom);
CREATE INDEX IF NOT EXISTS profiles_platform ON profiles (platform, cycle);
CREATE INDEX IF NOT EXISTS cyclones_sid ON cyclones (sid, time);
"""


def _nullable(values) -> list:
    return [None if pd.isna(v) else float(v) for v in values]


def load_profiles(connection) -> int:
    """Replace the profile table with the current Parquet tables."""
    levels = depths()
    count = 0
    with connection.cursor() as cursor:
        cursor.execute(SCHEMA)
        cursor.execute("TRUNCATE profiles RESTART IDENTITY")
        for path in sorted(PROFILES.glob("*.parquet")):
            if path.stem == "bgc":
                continue
            table = pd.read_parquet(path)
            copy = ("COPY profiles (source, platform, cycle, time, lat, lon, mode, region, scoring, max_depth, "
                    "temperature, salinity) FROM STDIN")
            with cursor.copy(copy) as stream:
                for row in table.to_dict("records"):
                    stream.write_row((
                        row["source"], row["platform"], row["cycle"], row["time"].to_pydatetime(), row["lat"],
                        row["lon"], row["mode"], row["region"], bool(row["scoring"]), row["max_depth"],
                        _nullable(row[f"t{z}"] for z in levels), _nullable(row[f"s{z}"] for z in levels),
                    ))
                    count += 1
        cursor.execute("UPDATE profiles SET geom = ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography")
        cursor.execute(INDEXES)
    connection.commit()
    return count


def read_cyclones() -> pd.DataFrame:
    """IBTrACS North Indian tracks as a tidy table."""
    path = DATA / "raw" / "ibtracs" / "ibtracs_north_indian.csv"
    raw = pd.read_csv(path, skiprows=[1], low_memory=False, keep_default_na=False, na_values=[" ", ""])
    # the US agency columns cover the whole record; the regional agency fills the gaps
    wind = pd.to_numeric(raw["USA_WIND"], errors="coerce").fillna(pd.to_numeric(raw["WMO_WIND"], errors="coerce"))
    pressure = pd.to_numeric(raw["USA_PRES"], errors="coerce").fillna(
        pd.to_numeric(raw["WMO_PRES"], errors="coerce"))
    return pd.DataFrame({
        "sid": raw["SID"], "name": raw["NAME"], "season": pd.to_numeric(raw["SEASON"], errors="coerce"),
        "time": pd.to_datetime(raw["ISO_TIME"]), "lat": pd.to_numeric(raw["LAT"], errors="coerce"),
        "lon": pd.to_numeric(raw["LON"], errors="coerce"), "wind_kt": wind, "pressure_hpa": pressure,
        "basin": raw["SUBBASIN"],
    }).dropna(subset=["time", "lat", "lon"])


def load_cyclones(connection) -> int:
    table = read_cyclones()
    with connection.cursor() as cursor:
        cursor.execute(SCHEMA)
        cursor.execute("TRUNCATE cyclones")
        with cursor.copy("COPY cyclones (sid, name, season, time, lat, lon, wind_kt, pressure_hpa, basin) "
                         "FROM STDIN") as stream:
            for row in table.to_dict("records"):
                clean = {k: (None if pd.isna(v) else v) for k, v in row.items()}
                season = None if clean["season"] is None else int(clean["season"])
                stream.write_row((clean["sid"], clean["name"], season, clean["time"].to_pydatetime(),
                                  clean["lat"], clean["lon"], clean["wind_kt"], clean["pressure_hpa"],
                                  clean["basin"]))
        cursor.execute("UPDATE cyclones SET geom = ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography")
        cursor.execute(INDEXES)
    connection.commit()
    return len(table)
