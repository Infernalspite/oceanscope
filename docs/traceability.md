# Traceability: ideation to build phases

Every item in the merged concept, and where it is built. Phase numbers refer to [build.md](../build.md).

## Platform goals (ideation §1–2)

| Item | Phase |
|---|---|
| Integrate satellite surface observations and ocean datasets | 1 |
| Self-supervised representation of the ocean surface | 5 |
| Temperature at 15 depth levels | 3 |
| Graph-based Argo spatial correction | 6 |
| Uncertainty and unreliable regions | 7 |
| Comparison with independent in-situ observations | 2, 13 |
| Machine-learning detection of unusual conditions | 9 |
| Interactive 3D environment | 4, 11 |
| North Indian Ocean; Bay of Bengal and Arabian Sea | 1, 4 |

## Layers (ideation §3)

| Layer / item | Phase |
|---|---|
| **OceanData:** satellite, model and in-situ harmonised to one grid, time, coordinates and units | 1 |
| Python, xarray, NetCDF4, CDO, xESMF | 0, 1 |
| **AquaDepth A:** SST, SSS, SSH/SLA, currents, winds | 1, 3 |
| Hybrid CNN–ViT, masked autoencoding, compact latent | 5 |
| **AquaDepth B:** depth-wise regression heads, every grid cell, 0.25° daily | 3, 5 |
| **AquaDepth C:** Argo matching, residuals, graph nodes, GAT, spatial corrections | 6 |
| Correction depends on quality, distance, uncertainty | 6 |
| **AquaDepth D:** 95% interval; ensembles, MC dropout, quantile, conformal | 7 |
| **ModelMatch:** AI vs Argo vs GLORYS, labels kept apart from independent data | 2, 13 |
| RMSE, MAE, bias, correlation, R² | 2 |
| By depth, basin, monsoon season, region | 2 |
| With and without GNN correction | 6 |
| **OceanAnomaly:** subsurface warming, thermocline, gradients, heatwaves, departures from history | 9 |
| Z-score, Isolation Forest, autoencoders | 9 |
| Uncertainty-aware flags | 9 |
| **OceanVerse:** 3D globe | 11 |
| Temperature volume, depth slider, vertical slicing | 4, 11 |
| Uncertainty overlay | 11 |
| Surface and depth-wise currents | 11 |
| Daily and historical time navigation | 4, 11 |
| Parameter selection | 11 |
| **OceanTime:** historical and monsoon comparisons | 10 |
| Pre- and post-cyclone analysis | 10 |
| Thermal structure analysis, regional reports, downloads | 10 |
| Fisheries thermal indicators, heat content for cyclone research | 10 |
| Presented as research support, not advisories | 10 |
| **Outputs:** API, depth analytics, historical analysis, scientific reports | 4, 10 |

## Data and validation decisions (ideation §4)

| Item | Phase |
|---|---|
| All listed datasets ([datasets.md](datasets.md)) | 1 |
| GLORYS treated as reference, not ground truth | 2 |
| Separate correction and evaluation observations | 2, 6 |
| No artificial daily observations | 1 |
| Argo QC flags, satellite masks, units, missing data | 1 |

## Stack (ideation §5)

| Item | Phase |
|---|---|
| React, TypeScript, Vite | 4 |
| CesiumJS, Three.js, WebGL, Deck.gl | 4, 11 |
| FastAPI | 4 |
| PyTorch, Lightning, custom CNN/ViT | 3, 5 |
| PyTorch Geometric | 6 |
| scikit-learn | 2, 9 |
| SHAP, attention attribution | 8 |
| PostgreSQL, PostGIS | 0, 1 |
| Plotly | 4, 11 |
| Zarr, NetCDF | 1 |
| MLflow and DVC | 0 |
| CNN baseline first, then additions as separate experiments | 3, 5, 6 |

## Innovations, experiments and levels (ideation §6–7)

| Item | Phase |
|---|---|
| Self-supervised satellite embeddings | 5 |
| Continuous-depth reconstruction | 12 |
| Argo-based GNN correction | 6 |
| Physics-informed regularisation | 5 |
| Uncertainty-aware reconstruction | 7 |
| 3D scientific visualisation | 11 |
| Experiment 1: pretraining | 5 |
| Experiment 2: GNN correction by distance | 6 |
| Experiment 3: uncertainty vs error | 7 |
| Level 1 MVP | 1–4 |
| Level 2: embeddings, GNN, uncertainty, comparison, anomalies, monsoon conditioning | 5–9 |
| Level 3: continuous depth, assistant, chlorophyll and salinity, cyclone replay, fisheries and heatwave indicators, operational ingestion and deployment | 10, 12 |

## Identity and paper (ideation §8–10)

| Item | Phase |
|---|---|
| SDG 14, research project, both paper titles | 13 |

## 3D viewer problem statement (PS 26067)

| Requirement | Phase |
|---|---|
| Volume rendering, depth slices, isosurfaces, animation | 11 |
| Temperature, salinity, current vectors | 11 |
| Argo, glider, CTD, BGC overlay with profile charts | 4, 11 |
| NetCDF and text ingestion, plug-in design | 1, 11 |
| Colour-bar editor, variable selector, opacity, vertical exaggeration | 11 |
| REST and OPeNDAP backend, deployable without client installs | 4, 11, 12 |
| OGC WMS/WCS, CF conventions | 11 |
| Science communication and outreach | 11 |

## Additions from the expanded ideation

| Item | Phase |
|---|---|
| Trust layer | 7 |
| Argo fine-tuning | 5 |
| Next-float map, data denial | 10 |
| D20, D26, TCHP, heat content, layer depths | 10 |
| Cyclone replay | 10 |
| Explain this point, embedding explorer | 8 |
