# build.md: OceanScope + AquaDepth

The phased build plan. Reasoning is in [ideation-expanded.md](ideation-expanded.md), data details in [docs/datasets.md](docs/datasets.md), and the item-by-item coverage check in [docs/traceability.md](docs/traceability.md).

**Scope:** the whole ideation is built, at full capacity. Nothing is deferred or dropped. Where two methods compete, both are built and stay selectable; experiments only decide which is the default.

**If something blocks** (an account, a dataset, compute, disk), it is requested from the project owner. Scope is not cut to work around it.

**No dates:** no deadline has been given, so each phase has an exit gate instead.

## How GitHub is updated

- One milestone and one tracking issue per phase, with the phase's checkboxes.
- Each phase is built on a branch `phase/NN-name`, pushed as work progresses.
- When the gate passes: merge, tick the issue, close the milestone, update the status table in the README.

---

## 1. Development machine

| Found | Decision |
|---|---|
| RTX 3050 Laptop, 4 GB VRAM | Mixed precision, patch training, gradient accumulation. Move to a cloud GPU if a run does not fit. |
| 15.3 GB RAM | Memory-mapped and chunked data loading |
| 214 GB free | Subset on the server; process month by month; an external drive if raw copies should be kept |
| Python 3.12 available | Use 3.12 for the project environment |
| WSL (Ubuntu) and Docker | Run CDO, xESMF and PostgreSQL/PostGIS in Linux containers |
| No Node.js | Install Node LTS for Phase 4 |

## 2. Architecture

```mermaid
flowchart TD
    S[Satellite observations] --> ING[OceanData: ingestion and harmonisation]
    G[GLORYS reanalysis] --> ING
    A[Argo and INCOIS observations] --> ING
    C[ONI, IOD, IBTrACS] --> ING
    ING --> ENC[Self-supervised CNN-ViT encoder]
    ENC --> REG[Depth-wise reconstruction, 15 levels]
    REG --> GNN[Argo GNN residual correction]
    GNN --> UNC[Uncertainty estimation]
    UNC --> MM[ModelMatch: validation]
    UNC --> AN[OceanAnomaly]
    UNC --> EX[Explainability]
    UNC --> API[OceanScope API]
    MM --> API
    AN --> API
    EX --> API
    API --> V[OceanVerse: 3D explorer]
    API --> T[OceanTime: analysis and reports]
```

## 3. Stack

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| 3D globe | CesiumJS |
| 3D ocean volume | Three.js / WebGL (react-three-fiber) |
| Geospatial layers | Deck.gl |
| Charts | Plotly |
| Backend | Python, FastAPI |
| Processing | xarray, NumPy, NetCDF4, CDO, xESMF, `gsw`, `argopy` |
| Deep learning | PyTorch, PyTorch Lightning, custom CNN and ViT |
| Graph learning | PyTorch Geometric (Graph Attention Network) |
| Anomaly detection | scikit-learn, PyTorch autoencoders |
| Uncertainty | Deep ensembles, MC dropout, quantile regression, conformal prediction |
| Explainability | SHAP, attention attribution, integrated gradients (Captum) |
| Database | PostgreSQL + PostGIS |
| Storage | Zarr, NetCDF |
| Experiment tracking | MLflow (runs) and DVC (data versions) |

The three renderers have separate jobs: Cesium for where in the world, Deck.gl for map layers, Three.js for inside the water.

## 4. Repository layout

```
configs/            domain, products, splits, models
src/oceandata/      download, regrid, QC, store
src/aquadepth/      baselines, encoder, reconstruction, correction, uncertainty
src/modelmatch/     metrics, splits, validation reports
src/oceananomaly/   detectors, heatwaves
src/oceantime/      derived products, history, events, reports
src/explain/        SHAP, attention, integrated gradients
src/api/            FastAPI, assistant
web/                OceanVerse frontend
deploy/             Docker Compose, scheduled ingestion
tests/              unit and leakage tests
paper/              manuscript, figures
data/               git-ignored
```

## 5. Data specification

**Domain:** 5–30°N, 45–105°E, 0.25°, daily. 100 × 240 cells (centres 5.125–29.875, 45.125–104.875).
**Depths:** 0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m.
**Demonstration regions:** Bay of Bengal and Arabian Sea.
**Masks:** land, seafloor, and waters outside the North Indian Ocean (Persian Gulf, Gulf of Thailand, South China Sea).

All datasets and how each is used are in [docs/datasets.md](docs/datasets.md).

**Model inputs:** SST (OSTIA, MUR), SSS (SMOS, SMAP), SLA (DUACS), currents U/V (OSCAR), winds U/V (CCMP, ASCAT), day of year, latitude, longitude, ONI, IOD, and a missing-data mask per channel.

**Honest cadence:** every channel records its real time window (for example SMAP's 8-day mean). Gaps are masked, and interpolated values are never labelled as observations.

## 6. Evaluation protocol

Fixed before any training.

| Split | Years | Used for |
|---|---|---|
| Train | 2010–2020 | Weights, climatology, normalisation, Argo fine-tuning |
| Validation | 2021 | Choosing models |
| Calibration | 2022 | Uncertainty intervals |
| Test | 2023–2024 | Final numbers for frozen models |
| Sealed | 2025 | Near-real-time shift check |

A 30-day gap starts validation, calibration and test.

**Leakage rules, enforced by tests**
- No validation, calibration or test date enters training or pretraining.
- Climatology and normalisation use training years only.
- Correction floats and scoring floats are separated by float ID.
- No GLORYS- or Argo-derived field is an input; salinity and SST products are audited for in-situ blending.

**Independence:** GLORYS assimilates in-situ profiles. It is the training reference, not ground truth, so whole years are held out.

**Metrics:** RMSE, MAE, mean bias, correlation (raw and anomaly), R², skill against climatology.
**Reported by:** each of the 15 depths; Arabian Sea, Bay of Bengal, equatorial and coastal/open-ocean regions; winter monsoon, pre-monsoon, southwest monsoon, post-monsoon; year; with and without GNN correction.

---

## 7. Phases

```
0 → 1 → 2 → 3 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13
    └──→ 4 (first viewer, alongside 2 and 3)
```

### Phase 0: Setup
- [x] GitHub repository, milestones and issues
- [ ] Python 3.12 environment, pinned dependencies, test runner, CUDA PyTorch
- [ ] Linux container for CDO and xESMF; PostgreSQL + PostGIS container
- [ ] MLflow and DVC
- [ ] Project owner creates the Copernicus Marine and NASA Earthdata accounts and logs in
- [ ] One small sample downloaded from every data source

**Gate:** every source returns a sample and a tensor runs on the GPU.

### Phase 1: OceanData, multisource integration
- [ ] One month end to end for every dataset (May 2023)
- [ ] Downloaders with server-side subsetting and resume
- [ ] Unit, coordinate and time harmonisation; quality flags and masks
- [ ] Regridding with CDO / xESMF
- [ ] Argo: good QC flags, adjusted values, pressure to depth, in-situ to potential temperature, 15 levels without bridging large gaps
- [ ] Backfill all datasets (2010–2025; 1993–2009 surface fields for pretraining)
- [ ] INCOIS gridded Argo, value-added products and Indian floats ingested
- [ ] Gliders, CTD and BGC-Argo ingested
- [ ] Zarr/NetCDF stores, PostGIS tables, DVC snapshot

**Gate:** coverage report for every dataset and year, one plot per field, data tests pass.

### Phase 2: ModelMatch and baselines
- [ ] Metrics, splits and report generator
- [ ] Climatology, ridge regression, LightGBM, per-pixel neural network
- [ ] GLORYS and ARMOR3D scored against Argo as references

**Gate:** one command regenerates the baseline table.

### Phase 3: AquaDepth CNN baseline
- [ ] CNN with depth-wise regression heads for all 15 levels
- [ ] Masked, area-weighted loss on anomalies plus a vertical-gradient term
- [ ] Evaluation against 2021 Argo and GLORYS

**Gate:** at 50–200 m, at least 10% lower RMSE than climatology, and lower than ridge.

### Phase 4: OceanScope first viewer
- [ ] FastAPI service for volumes, profiles, sections and Argo
- [ ] 3D temperature block, depth slider, date picker, vertical section
- [ ] Argo markers with click-through profiles
- [ ] Starts on GLORYS; AquaDepth plugs in after Phase 3

**Gate:** 30 fps or better on this laptop; profile clicks work.

### Phase 5: Satellite embeddings and reconstruction research
- [ ] Hybrid CNN–ViT encoder with a compact latent embedding
- [ ] Masked-autoencoder pretraining on 1993–2020 surface fields
- [ ] **Experiment 1:** CNN vs CNN–ViT vs pretrained CNN–ViT, against Argo, 3 seeds
- [ ] Monsoon, ONI and IOD conditioning
- [ ] Physics-informed regularisation: vertical-gradient statistics (allowing real Bay of Bengal inversions), physical bounds, agreement with observed SST
- [ ] Fine-tuning on training-period Argo to reduce reanalysis bias
- [ ] Input studies: OSTIA vs MUR (plus sub-grid SST fronts), SMOS vs SMAP, CCMP vs ASCAT (plus wind-stress curl), chlorophyll, each variable removed, 7 and 30 days of history

**Gate:** results for every experiment recorded; default model frozen.

### Phase 6: Argo GNN residual correction
- [ ] Match profiles by date and location; compute out-of-sample residuals
- [ ] Graph of observations and grid cells; Graph Attention Network in PyTorch Geometric
- [ ] Correction weighted by observation quality, distance, age and uncertainty
- [ ] Optimal-interpolation baseline
- [ ] **Experiment 2:** satellite only vs interpolation vs GNN, by distance from floats

**Gate:** all three compared on unseen 2021 floats; the best is the default.

### Phase 7: Uncertainty estimation
- [ ] Deep ensemble, MC dropout, quantile regression
- [ ] Conformal calibration by depth and basin on 2022 Argo
- [ ] Trust layer: interval, skill at that depth, distance to nearest float
- [ ] **Experiment 3:** predicted uncertainty against actual error

**Gate:** 90% intervals cover 85–95% of held-out observations.

### Phase 8: Explainability
- [ ] SHAP on the input variables
- [ ] Attention attribution for the ViT and GAT
- [ ] "Explain this point" with integrated gradients
- [ ] Embedding explorer by season and IOD phase

**Gate:** explanations for test cases are consistent across seeds and methods, or the disagreement is documented.

### Phase 9: OceanAnomaly
- [ ] Z-score detector
- [ ] Isolation Forest (multivariate)
- [ ] Spatio-temporal autoencoder
- [ ] Marine heatwaves, surface and subsurface (Hobday definition)
- [ ] Subsurface warming, thermocline anomalies, unusual vertical gradients, departures from history
- [ ] Uncertainty and data-coverage gating, so a poorly observed area is not flagged as an event

**Gate:** detectors compared on events seen in Argo and INCOIS data.

### Phase 10: OceanTime, history and applications
- [ ] D20, D26, TCHP, ocean heat content, isothermal and mixed layer depth
- [ ] Historical and monsoon comparisons; thermal structure analysis
- [ ] Pre- and post-cyclone analysis and replay (IBTrACS)
- [ ] Fisheries thermal indicators and marine heatwave research indicators
- [ ] Regional reports and data downloads
- [ ] Next-float map and data-denial study
- [ ] Every output labelled research support, not an operational advisory

**Gate:** derived products checked against Argo and INCOIS value-added products.

### Phase 11: OceanVerse, full 3D platform
- [ ] Cesium globe of the North Indian Ocean
- [ ] Temperature volume, 15-level depth slider, vertical slicing, isotherm surfaces
- [ ] Surface and depth-wise currents
- [ ] Daily and historical time navigation and animation
- [ ] Parameter selection: temperature, salinity, chlorophyll, currents and new variables
- [ ] Source switch: AquaDepth, GLORYS, climatology, differences
- [ ] Uncertainty overlay, trust layer, anomalies
- [ ] Argo, glider, CTD and BGC overlays with profile charts and timestamps
- [ ] Colour-bar editor (palette, range, linear/log), opacity, vertical exaggeration
- [ ] Plug-in readers for NetCDF and delimited text
- [ ] CF export, OPeNDAP, OGC WMS/WCS
- [ ] Public outreach mode with guided tours

**Gate:** every viewer row in the traceability table works in a clean container.

### Phase 12: Extensions
- [ ] Continuous-depth temperature prediction
- [ ] Subsurface salinity reconstruction
- [ ] Chlorophyll reconstruction (surface and subsurface, checked with BGC-Argo)
- [ ] Natural-language ocean assistant that answers from platform data
- [ ] Operational near-real-time ingestion and daily inference
- [ ] Deployment with Docker Compose

**Gate:** each extension passes its own validation; a scheduled run completes unattended.

### Phase 13: Evaluation, paper and release
- [ ] Frozen models on test 2023–2024, then the sealed 2025 check
- [ ] Paper for the platform and for AquaDepth
- [ ] Model card, data provenance, demo script, SDG 14 framing
- [ ] Reproduction from a fresh clone

**Gate:** headline tables reproduce from stored data.

---

## 8. Risks

| Risk | Response |
|---|---|
| 4 GB VRAM too small for pretraining or ensembles | Move to a cloud GPU |
| MUR, OSCAR and CCMP global files are very large | Server-side subsetting; add an external drive if raw copies are needed |
| Little skill below about 300 m | Show it openly with wide intervals |
| A method loses to its baseline | Keep it available, default to the winner, report it |
| Portal outages | Resumable monthly jobs; mirrors |
| INCOIS or NRT feeds change | Versioned readers and coverage checks |

## 9. Prerequisites

See "Prerequisites" in [docs/datasets.md](docs/datasets.md): two free accounts now; compute, keys and optional data later.
