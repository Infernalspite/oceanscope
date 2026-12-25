# Data provenance

Where every input comes from, on what terms, and what is done to it. Identifiers and coverage: [datasets.md](datasets.md). Files and dates held: [../reports/provenance.md](../reports/provenance.md). This repository redistributes no data; each user downloads from the provider and accepts the provider's terms.

| Provider | Products | Terms (check the provider's current page) |
|---|---|---|
| Copernicus Marine Service | GLORYS12V1, biogeochemistry reanalysis, OSTIA, DUACS, L4 and ASCAT winds, ocean colour, salinity, ARMOR3D, in-situ TAC | Free and open; acknowledge the service and cite the product DOIs |
| NASA PO.DAAC and OB.DAAC | MUR, OSCAR, CCMP, SMAP, MODIS-Aqua | Open; cite the datasets |
| NOAA | SMOS (CoastWatch), ONI (CPC), DMI (PSL), IBTrACS (NCEI), ETOPO 2022 | Public; cite |
| INCOIS | gridded Argo, value-added products, Indian floats, satellite composites | See INCOIS data policy; cite INCOIS |
| Argo GDAC (Ifremer) | core and BGC profiles | Free; acknowledge the International Argo Program |

Acknowledgement for Argo: these data were collected and made freely available by the International Argo Program and the national programs that contribute to it. The Argo Program is part of the Global Ocean Observing System.

## What is done to the data

1. Only the project area is read (server-side subsets where the service allows it).
2. Provider quality flags are applied; for Argo, adjusted values with good flags.
3. Area-weighted means onto the 0.25° grid; 3D fields interpolated to the 15 depths; checked against CDO and xESMF (`reports/regrid_crosscheck.md`).
4. Argo pressure to depth and in-situ to potential temperature (TEOS-10).
5. Land, sea floor and waters outside the North Indian Ocean masked. Gaps stay gaps.
6. Climatology and normalisation from 2010–2020 only.

## Independence

GLORYS, ARMOR3D and the multi-observation salinity blend in-situ data: they are references, not independent truth. Floats used by the correction and floats used for scoring are kept apart by identifier.
