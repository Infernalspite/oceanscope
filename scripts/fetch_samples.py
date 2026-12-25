"""Download one small sample from every data source into data/samples/<name>/.

Run with:  python -I scripts/fetch_samples.py [--only name ...]
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import truststore

# Check certificates with the operating system's store. INCOIS omits an intermediate certificate,
# which Windows can complete and Python's bundled list cannot. Verification stays on.
truststore.inject_into_ssl()

import numpy as np
import pandas as pd
import requests
import xarray as xr

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
DAY = "2023-05-10"
LAT = (10.0, 12.0)
LON = (60.0, 62.0)
# the whole project area, for sources whose daily files have gaps
AREA_LAT = (5.0, 30.0)
AREA_LON = (45.0, 105.0)
# near-real-time feeds only keep recent years, so they need a recent day
RECENT = (date.today() - timedelta(days=10)).isoformat()
INCOIS = "https://erddap.incois.gov.in/erddap"


class NeedsLogin(Exception):
    pass


def folder(name: str) -> Path:
    path = SAMPLES / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_url(url: str, path: Path) -> Path:
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with path.open("wb") as handle:
            for chunk in response.iter_content(1 << 16):
                handle.write(chunk)
    return path


def check_grid(path: Path) -> Path:
    with xr.open_dataset(path) as ds:
        if not any(np.isfinite(v.values).any() for v in ds.data_vars.values() if v.dtype.kind == "f"):
            raise ValueError("file has no finite values")
    return path


def erddap_grid(
    server: str, dataset: str, variable: str, when: str, name: str, lat: tuple = LAT, lon: tuple = LON
) -> Path:
    info = requests.get(f"{server}/info/{dataset}/index.json", timeout=120)
    info.raise_for_status()
    query = variable
    for row in info.json()["table"]["rows"]:
        if row[0] != "dimension":
            continue
        dim = row[1]
        count = int(row[4].split("nValues=")[1].split(",")[0])
        if dim == "time":
            query += f"[({when})]"
        elif dim == "latitude":
            query += f"[({lat[0]}):({lat[1]})]"
        elif dim == "longitude":
            query += f"[({lon[0]}):({lon[1]})]"
        else:  # depth or altitude: keep every level
            query += f"[0:1:{count - 1}]"
    url = f"{server}/griddap/{dataset}.nc?{requests.utils.quote(query)}"
    return check_grid(save_url(url, folder(name) / f"{name}.nc"))


# ---------------------------------------------------------------- open sources
def oni() -> Path:
    url = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    return save_url(url, folder("oni") / "oni.ascii.txt")


def dmi() -> Path:
    url = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"
    return save_url(url, folder("dmi") / "dmi.had.long.data")


def ibtracs() -> Path:
    url = (
        "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
        "v04r01/access/csv/ibtracs.NI.list.v04r01.csv"
    )
    return save_url(url, folder("ibtracs") / "ibtracs_north_indian.csv")


def smos() -> Path:
    server = "https://coastwatch.noaa.gov/erddap"
    # one day of satellite passes leaves gaps, so take the whole project area
    when = f"{DAY}T12:00:00Z"
    return erddap_grid(server, "noaacwSMOSsssDaily", "sss", when, "smos", lat=AREA_LAT, lon=AREA_LON)


def argo() -> Path:
    """One float profile, taken from the Argo data assembly centre's file archive."""
    gdac = "https://data-argo.ifremer.fr"
    index = folder("argo") / "ar_index_global_prof.txt.gz"
    if not index.exists():
        save_url(f"{gdac}/ar_index_global_prof.txt.gz", index)
    table = pd.read_csv(index, comment="#", usecols=["file", "date", "latitude", "longitude"], dtype={"date": str})
    near = table[
        table.latitude.between(5, 25) & table.longitude.between(55, 75) & table.date.str.startswith("202305", na=False)
    ].sort_values("date")
    if near.empty:
        raise ValueError("no profile found in the index")
    remote = near.file.iloc[0]
    return check_grid(save_url(f"{gdac}/dac/{remote}", folder("argo") / Path(remote).name))

def incois_argo() -> Path:
    return erddap_grid(INCOIS, "incois_argo_mnt_VAM", "TEMP", "2023-05-15T00:00:00Z", "incois_argo")


def incois_value_added() -> Path:
    name = "incois_value_added"
    return erddap_grid(INCOIS, "incois_valueadded_products_datasets", "D26", "2018-05-10T00:00:00Z", name)


def incois_ascat() -> Path:
    return erddap_grid(INCOIS, "ascat_daily_datasets", "eastward_wind", f"{DAY}T12:00:00Z", "incois_ascat")


def incois_floats() -> Path:
    query = "PLATFORM_NUMBER,time,latitude,longitude,PRES,TEMP&time%3E=2023-05-01&time%3C=2023-05-03"
    url = f"{INCOIS}/tabledap/Indian_ARGO_Floats.csv?{query}"
    return save_url(url, folder("incois_floats") / "indian_argo_floats.csv")


# ------------------------------------------------- Copernicus Marine (account)
def signed_in_copernicus():
    import copernicusmarine

    if not copernicusmarine.login(check_credentials_valid=True):
        raise NeedsLogin("python scripts/login.py copernicus")
    return copernicusmarine


def insitu() -> Path:
    """One glider and one ship CTD file with observations inside the project area.

    Fetched by name: they are rare here, and a short date window returns only floats, buoys and moorings.
    The product's file index is no guide on its own, because boxes that cross the dateline look like
    they lie inside the area. So the positions in each file are checked.
    """
    target = folder("insitu")
    wanted = ("GL_PR_GL_2801950.nc", "AR_PR_CT_58UO.nc")
    signed_in_copernicus().get(
        dataset_id="cmems_obs-ins_glo_phybgcwav_mynrt_na_irr",
        dataset_part="history",
        regex="(" + "|".join(name.replace(".", r"\.") for name in wanted) + ")$",
        output_directory=target,
        no_directories=True,
        overwrite=True,
        disable_progress_bar=True,
    )
    missing = [name for name in wanted if not (target / name).exists()]
    if missing:
        raise ValueError(f"not downloaded: {missing}")
    for name in wanted:
        with xr.open_dataset(check_grid(target / name)) as ds:
            lat, lon = ds["LATITUDE"].values, ds["LONGITUDE"].values
            inside = (lat >= AREA_LAT[0]) & (lat <= AREA_LAT[1]) & (lon >= AREA_LON[0]) & (lon <= AREA_LON[1])
            if not inside.any():
                raise ValueError(f"{name} has no observations inside the project area")
    return target / wanted[0]


def copernicus(
    name: str,
    dataset: str,
    variables: list[str],
    depth: tuple | None = None,
    day: str = DAY,
    lat: tuple = LAT,
    lon: tuple = LON,
):
    def fetch() -> Path:
        copernicusmarine = signed_in_copernicus()
        extra = {"minimum_depth": depth[0], "maximum_depth": depth[1]} if depth else {}
        copernicusmarine.subset(
            dataset_id=dataset,
            variables=variables,
            minimum_longitude=lon[0],
            maximum_longitude=lon[1],
            minimum_latitude=lat[0],
            maximum_latitude=lat[1],
            start_datetime=f"{day}T00:00:00",
            end_datetime=f"{day}T23:59:59",
            output_directory=folder(name),
            output_filename=f"{name}.nc",
            overwrite=True,
            disable_progress_bar=True,
            **extra,
        )
        return check_grid(folder(name) / f"{name}.nc")

    return fetch


# -------------------------------------------------------- NASA (Earthdata login)
def nasa(name: str, short_name: str, lat: tuple = LAT, lon: tuple = LON, **search):
    def fetch() -> Path:
        import earthaccess

        try:
            signed_in = earthaccess.login(strategy="netrc").authenticated
        except Exception:  # noqa: BLE001 - no stored login
            signed_in = False
        if not signed_in:
            raise NeedsLogin("python scripts/login.py earthdata")
        found = earthaccess.search_data(short_name=short_name, temporal=(DAY, DAY), count=1, **search)
        if not found:
            raise ValueError("no file found for the sample day")
        remote = earthaccess.open(found)[0]
        with xr.open_dataset(remote, engine="h5netcdf") as ds:
            for low, high, names, wrap in (
                (*lat, ("lat", "latitude"), False),
                (*lon, ("lon", "longitude"), True),
            ):
                coord = next(ds[n] for n in names if n in ds.variables)
                values = coord.values % 360 if wrap else coord.values
                index = np.where((values >= low) & (values <= high))[0]
                ds = ds.isel({coord.dims[0]: index})
            path = folder(name) / f"{name}.nc"
            ds.load().to_netcdf(path, engine="h5netcdf")
        return check_grid(path)

    return fetch


SOURCES = {
    "oni": oni,
    "dmi": dmi,
    "ibtracs": ibtracs,
    "smos": smos,
    "argo": argo,
    "incois_argo": incois_argo,
    "incois_value_added": incois_value_added,
    "incois_ascat": incois_ascat,
    "incois_floats": incois_floats,
    "glorys": copernicus("glorys", "cmems_mod_glo_phy_my_0.083deg_P1D-m", ["thetao"], depth=(0, 1100)),
    "duacs": copernicus("duacs", "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D", ["sla"]),
    "ostia": copernicus("ostia", "METOFFICE-GLO-SST-L4-REP-OBS-SST", ["analysed_sst"]),
    "ascat": copernicus(
        "ascat",
        "cmems_obs-wind_glo_phy_my_l3-metopb-ascat-asc-0.25deg_P1D-i",
        ["eastward_wind", "northward_wind"],
        lat=AREA_LAT,
        lon=AREA_LON,
    ),
    # the 0.25 degree version of this product stops in 2009
    "wind_l4": copernicus(
        "wind_l4", "cmems_obs-wind_glo_phy_my_l4_0.125deg_PT1H", ["eastward_wind", "northward_wind"]
    ),
    "ocean_colour": copernicus(
        "ocean_colour", "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D", ["CHL"]
    ),
    "bgc_reanalysis": copernicus(
        "bgc_reanalysis", "cmems_mod_glo_bgc_my_0.25deg_P1D-m", ["chl"], depth=(0, 200)
    ),
    "armor3d": copernicus("armor3d", "cmems_obs-mob_glo_phy_my_0.125deg_P1D-m", ["to"], depth=(0, 1100)),
    "sss_multiobs": copernicus("sss_multiobs", "cmems_obs-mob_glo_phy-sss_my_multi_P1D-m", ["sos"]),
    "insitu": insitu,
    # near-real-time feeds used by the operational mode
    "duacs_nrt": copernicus(
        "duacs_nrt", "cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D", ["sla"], day=RECENT
    ),
    "ostia_nrt": copernicus(
        "ostia_nrt", "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2", ["analysed_sst"], day=RECENT
    ),
    "wind_nrt": copernicus(
        "wind_nrt",
        "cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H",
        ["eastward_wind", "northward_wind"],
        day=RECENT,
    ),
    "oscar_interim": nasa("oscar_interim", "OSCAR_L4_OC_INTERIM_V2.0"),
    "mur": nasa("mur", "MUR-JPL-L4-GLOB-v4.1"),
    "smap": nasa(
        "smap",
        "SMAP_JPL_L3_SSS_CAP_8DAY-RUNNINGMEAN_V5",
        granule_name=f"SMAP_L3_SSS_{DAY.replace('-', '')}_8DAYS*",
    ),
    "oscar": nasa("oscar", "OSCAR_L4_OC_FINAL_V2.0"),
    "ccmp": nasa("ccmp", "CCMP_WINDS_10M6HR_L4_V3.1"),
    "nasa_colour": nasa(
        "nasa_colour",
        "MODISA_L3m_CHL",
        lat=AREA_LAT,
        lon=AREA_LON,
        granule_name=f"*.{DAY.replace('-', '')}.*DAY.*9km*",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    failed = waiting = 0
    for name in parser.parse_args().only:
        try:
            path = SOURCES[name]()
            print(f"OK           {name:20s} {path.stat().st_size / 1024:10.1f} KB", flush=True)
        except NeedsLogin as hint:
            waiting += 1
            print(f"NEEDS LOGIN  {name:20s} run: {hint}", flush=True)
        except Exception as error:  # noqa: BLE001 - report every source, then fail at the end
            failed += 1
            print(f"FAILED       {name:20s} {type(error).__name__}: {str(error)[:300]}", flush=True)
    print(f"\n{failed} failed, {waiting} waiting for a login")
    return 1 if failed or waiting else 0


if __name__ == "__main__":
    sys.exit(main())
