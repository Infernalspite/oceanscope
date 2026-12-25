# Datasets

Coverage was checked on 25 December 2026 from public catalogue metadata. **Every source has returned a sample** (one day, or one file), through `scripts/fetch_samples.py`. Downloads are in progress; `reports/provenance.md` counts what is held.

Notes from the sample downloads:
- INCOIS ERDDAP sends an incomplete certificate chain. Python needs the `truststore` package to verify it through the operating system.
- On the sample day (10 May 2023) these had gaps, counting land cells as gaps: SMOS salinity had values in about 5% of cells, MODIS chlorophyll in 9%, and one Metop-B ASCAT pass in 18%. Salinity needs SMAP and multi-day windows beside SMOS.
- ASCAT is split by satellite: the Metop-A datasets cover 2007 to November 2021, Metop-B starts in 2019. Training years need Metop-A.
- The 0.25° version of the gap-filled Copernicus wind stops in 2009. Use the 0.125° version, which starts in 2007.
- The Copernicus near-real-time sea level, SST and wind datasets only reach back to 2024.
- Gliders are rare here: the in-situ file index shows two glider files wholly inside the area, from 2021 onwards.
- The in-situ file index cannot be trusted by its boxes alone. Ship files that cross the dateline appear to lie inside the area, so positions have to be checked in each file.
- OSCAR grids are ordered (time, longitude, latitude), unlike the others.

## Named in the ideation

| Dataset | Use | Source / ID | Coverage | Access |
|---|---|---|---|---|
| OSTIA | SST input | Copernicus `SST_GLO_SST_L4_REP_OBSERVATIONS_010_011` | 1981-10 → 2026-06 | Copernicus account |
| MUR | Second SST, fine-scale fronts | PO.DAAC `MUR-JPL-L4-GLOB-v4.1` | 2002-05 → 2026-12 | Earthdata |
| SMOS | Salinity input | NOAA CoastWatch ERDDAP `noaacwSMOSsssDaily` | 2010-06 → 2026-12 | Open |
| SMAP | Salinity input | PO.DAAC `SMAP_JPL_L3_SSS_CAP_8DAY-RUNNINGMEAN_V5` | 2015-04 → 2026-12 | Earthdata |
| DUACS | Sea level anomaly input | Copernicus `SEALEVEL_GLO_PHY_L4_MY_008_047` | 1993 → 2026-05 | Copernicus account |
| OSCAR | Current U/V input | PO.DAAC `OSCAR_L4_OC_FINAL_V2.0`, `..._INTERIM_V2.0` | 1993 → 2026-12 | Earthdata |
| CCMP | Wind input | PO.DAAC `CCMP_WINDS_10M6HR_L4_V3.1` | 1993 → 2026-10 | Earthdata |
| ASCAT | Second wind source | Copernicus `WIND_GLO_PHY_L3_MY_012_005` | 2007 → 2026-08 | Copernicus account |
| ASCAT (INCOIS) | Cross-check | INCOIS ERDDAP `ascat_daily_datasets` | 2007-03 → 2023-05 | Open |
| GLORYS12V1 | Training target; T, S, U, V layers | Copernicus `GLOBAL_MULTIYEAR_PHY_001_030` | 1993 → 2026-11 | Copernicus account |
| Argo | Fine-tune, correct, validate | `data-argo.ifremer.fr` | 2000s → now | Open |
| INCOIS gridded Argo | Regional validation | INCOIS ERDDAP `incois_argo_10day_McCreary`, `incois_argo_10d_VAM`, monthly versions (1°, 24 levels) | 2001/2004 → 2026-07 | Open |
| INCOIS value-added | Checks D20, D26, MLD, ILD, heat content | INCOIS ERDDAP `incois_valueadded_products_datasets` | 2004 → 2019 | Open |
| INCOIS Indian floats | Regional profiles | INCOIS ERDDAP `Indian_ARGO_Floats` | 2002 → 2025-04 | Open |
| ONI | Climate conditioning | NOAA CPC `oni.ascii.txt` | 1950 → SON 2026 | Open |
| IOD (DMI) | Climate conditioning | NOAA PSL `dmi.had.long.data` | to 2026-05 | Open |
| NASA Ocean Color | Chlorophyll | OB.DAAC `MODISA_L3m_CHL` | 2002-07 → 2026-05 | Earthdata |

## Added because the full plan needs them

| Dataset | Use | Source / ID | Access |
|---|---|---|---|
| Copernicus gap-filled wind | Complete wind fields, 2007 on | `WIND_GLO_PHY_L4_MY_012_006` | Copernicus account |
| Copernicus ocean colour | Gap-filled chlorophyll | `OCEANCOLOUR_GLO_BGC_L4_MY_009_104` | Copernicus account |
| Biogeochemistry reanalysis | Subsurface chlorophyll target | `GLOBAL_MULTIYEAR_BGC_001_029` | Copernicus account |
| In-situ profiles | Gliders and CTD | `INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030` | Copernicus account |
| ARMOR3D | Reference reconstruction | `MULTIOBS_GLO_PHY_TSUV_3D_MYNRT_015_012` | Copernicus account |
| Multi-observation salinity | Reference only (blends in-situ) | `MULTIOBS_GLO_PHY_S_SURFACE_MYNRT_015_013` | Copernicus account |
| IBTrACS | Cyclone tracks | NOAA NCEI, North Indian file | Open |
| Near-real-time feeds | Phase 12 | `SEALEVEL_..._NRT_008_046`, `SST_..._NRT_..._010_001`, `WIND_..._NRT_012_004`, plus OSCAR, SMAP, SMOS, Argo real-time | Accounts above |

## INCOIS satellite composites (cross-checks)

From the INCOIS ERDDAP server, over the project area, fetched by `scripts/download.py incois`. Coverage is what the server lists for each.

| Dataset ID | Content |
|---|---|
| `incois_argo_sst_weekly` | Weekly sea surface temperature from Argo |
| `ascat_mnt_datasets` | ASCAT winds, monthly |
| `incois_quickscat_daily_datasets`, `incois_quickscat_mnt_datasets` | QuikSCAT winds, daily and monthly |
| `incois_tmi_3day_datasets` | TRMM Microwave Imager, 3-day |
| `incois_oceansat2_datasets` | Oceansat-2 |
| `IRS_chlorophyll_datasets` | IRS chlorophyll |
| `NOAA_AVHRR_AMSR_datasets` | AVHRR and AMSR sea surface temperature |
| `AMSRE_MONTHLY_GLOBAL` | AMSR-E, monthly |

## Size

Global daily files are large: MUR about 700 MB, OSCAR 32 MB, CCMP 32 MB. For 2010–2025, MUR alone would be about 4 TB as full files, so only the North Indian Ocean part of each file is read.

## Prerequisites

| What | When | Notes |
|---|---|---|
| [Copernicus Marine account](https://data.marine.copernicus.eu/register) (free) | Phase 0 | Credentials stay out of the repository |
| [NASA Earthdata login](https://urs.earthdata.nasa.gov/users/new) (free) | Phase 0 | Same |
| OMNI moored-buoy data from INCOIS | Optional | INCOIS lists moored buoys as view-only, so this needs a formal request. It would add an independent check. |
| Cloud GPU | If 4 GB is not enough | Phases 5 and 7 are the likely ones |
| Cesium ion token (free) | Phase 11 | Only for Cesium's terrain and imagery services |
| LLM API key | Phase 12 | For the ocean assistant; set in `.env`, never committed |
| External drive | Optional | To keep raw downloads |
