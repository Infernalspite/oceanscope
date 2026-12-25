# OceanScope: A Self-Supervised Deep Learning Framework for Satellite-Based Subsurface Ocean Temperature Reconstruction and Uncertainty-Aware 3D Visualization

*Draft. Result sections are filled from `reports/` by `python paper/build.py`; a section that says "not run yet" has no numbers behind it. The model and its evaluation are described in the companion paper, `aquadepth.md`.*

## Abstract

A reconstruction of the subsurface ocean is only useful if its reader can see where it holds. OceanScope is an open platform for the North Indian Ocean that puts a satellite-based reconstruction, a reanalysis, climatology and float measurements on one grid, shows them in three dimensions with a calibrated uncertainty and a skill record next to every value, flags unusual conditions only where the estimate can support the flag, and serves the data through open interfaces.

## 1. Introduction

Ocean portals mostly show fields without saying how far they can be trusted at a place and depth. OceanScope's aim is an ocean reconstruction that knows where it can be trusted: every value has an interval, a skill rating by depth and basin, and a distance to the nearest float.

## 2. The platform

**Data layer.** Downloaders with resume for Copernicus Marine, NASA, NOAA, INCOIS and Argo; area-weighted regridding cross-checked against CDO and xESMF; quality flags kept; daily Zarr stores; observations in Parquet and PostGIS.

**Trust layer.** For a position and day: the calibrated 90% interval by depth, the skill of the model at that depth in that basin against validation floats, the share of the surface inputs observed, and the nearest float with its age.

**Unusual conditions.** Z-score, Isolation Forest, spatio-temporal autoencoder and marine-heatwave detection (Hobday definition) [1–3], with subsurface warming, thermocline shifts, unusual gradients and record values. A flag stands only if the surface was observed that day and the departure exceeds the uncertainty of the estimate.

**Change through time.** Isotherm depths (D20, D26), cyclone heat potential [4], heat content, isothermal and mixed layer depth; monsoon comparisons; the ocean under a cyclone track (IBTrACS [5]); fisheries thermal indicators; a map of where one more float would reduce uncertainty most, and a data-denial study of what the floats are worth.

**Explorer.** A globe, a volume block with isotherms and vertical sections, depth slider and animation, currents, overlays of Argo, glider, CTD and biogeochemical profiles, a colour-bar editor, uploads of NetCDF and delimited text through plug-in readers, guided tours, and an assistant that answers questions in words from the platform's own data.

**Open interfaces.** A REST API, CF-convention NetCDF and CSV downloads, OPeNDAP, OGC WMS and WCS.

**Operation.** A daily cycle fetches the near-real-time feeds, processes them, reconstructs the new days and records what happened.

## 3. Evaluation

Every derived product is checked against Argo and against the INCOIS value-added product; detectors are compared on events seen in Argo and INCOIS data.

### 3.1 Derived products

<!-- begin:derived_products -->
*Not run yet (`reports/derived_products.md` does not exist).*
<!-- end:derived_products -->

### 3.2 Unusual conditions

<!-- begin:anomalies -->
*Not run yet (`reports/anomalies.md` does not exist).*
<!-- end:anomalies -->

### 3.3 What the floats are worth

<!-- begin:data_denial -->
*Not run yet (`reports/data_denial.md` does not exist).*
<!-- end:data_denial -->

## 4. Relevance to Sustainable Development Goal 14

The platform supports target 14.a, more scientific knowledge and research capacity for ocean health: it uses open data, publishes its code and states its uncertainty. Its heatwave and subsurface-warming indicators are research inputs to work on marine ecosystems (target 14.2); they are not management advice. See `docs/sdg14.md`.

## 5. Limitations

Everything shown is research support, not an operational forecast or advisory. The limitations of the reconstruction (companion paper, section 7) carry through to every derived product. Heatwave thresholds come from an 11-year baseline, shorter than the 30 years the definition recommends. The assistant's wording comes from a language model and can be wrong even when the data it quotes are right; it shows which lookups it made.

## References

*To be checked against publisher records before submission.*

1. Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation forest. *ICDM*.
2. Hobday, A. J., et al. (2016). A hierarchical approach to defining marine heatwaves. *Progress in Oceanography* 141, 227–238.
3. Chandola, V., Banerjee, A., Kumar, V. (2009). Anomaly detection: a survey. *ACM Computing Surveys* 41, 15.
4. Leipper, D. F., Volgenau, D. (1972). Hurricane heat potential of the Gulf of Mexico. *Journal of Physical Oceanography* 2, 218–224.
5. Knapp, K. R., et al. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the American Meteorological Society* 91, 363–376.
