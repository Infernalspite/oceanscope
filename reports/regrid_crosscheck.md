# Regridding cross-check

Area-weighted means on the 0.25 degree grid from the project code, against xESMF
(conservative) and CDO (remapcon) on the same sample files. Cells on the edge of a
sample block are left out.

| Field | Tool | Cells | Mean difference | Largest difference |
|---|---|---|---|---|
| glorys_surface | xesmf | 36 | 0.00001 | 0.00002 |
| glorys_surface | cdo | 36 | 0.00000 | 0.00000 |
| glorys_100m | xesmf | 36 | 0.00001 | 0.00004 |
| glorys_100m | cdo | 36 | 0.00000 | 0.00000 |
| ostia_sst | xesmf | 36 | 0.00001 | 0.00004 |
| ostia_sst | cdo | 36 | 0.00001 | 0.00001 |

Largest difference 0.00004 °C (limit 0.02): the three methods agree.
