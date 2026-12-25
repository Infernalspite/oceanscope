# OceanScope + AquaDepth: plan

The one live document: where things stand, the idea, the architecture and the task checklist. Tick boxes here.

Detail: [ideation-expanded.md](ideation-expanded.md) (reasoning), [docs/datasets.md](docs/datasets.md) (every dataset), [docs/traceability.md](docs/traceability.md) (ideation item to phase), [docs/setup.md](docs/setup.md) (environment).

## 1. Where things stand (25 December 2026)

**Read this first in a new session.**

### Done
- Ideation expanded, phased plan written, public repository with one issue and milestone per phase.
- **Phase 0, complete and merged into `main`:** Python 3.12 environment with CUDA PyTorch, PostGIS and CDO/xESMF containers, MLflow, DVC, Copernicus Marine and NASA Earthdata logins (made by the owner), and a working sample from all 28 sources.
- **Phase 1, started on branch `phase/01`:**
  - Resumable download runner (`src/oceandata/runner.py`): finished files are skipped, partial files are never counted, retries, one run per provider, stops with 25 GB of disk left.
  - Area-weighted regridding with depth interpolation (`regrid.py`) and chunk-aligned tiles (`tiles.py`).
  - Copernicus downloader (`copernicus.py`, product list in `configs/products.yaml`), tested and running.
  - OPeNDAP subset helper (`opendap.py`) for NASA data.
  - 44 tests pass; lint clean.

### Running
- The full Copernicus download: about 10,500 files, temperature from 2010 first. At the measured speed of this connection (about 4.6 MB/s) it takes days.

```powershell
.\.venv\Scripts\python.exe scripts\download.py status
```
```powershell
.\.venv\Scripts\python.exe scripts\download.py copernicus
```

The second command starts or resumes it. It refuses if a copy is already running. Progress is in `data/logs/copernicus.log`.
Keep the laptop plugged in with the lid open; ask Claude to keep it awake during long downloads.

### Next, in order
1. **NASA downloader** (`src/oceandata/nasa.py`, add to `scripts/download.py`): server-side subsets through `opendap.py`.

   | Product | Range | Measured, one day |
   |---|---|---|
   | MUR SST 0.01° | 2002-06 to now | 7.8 MB, 24 s. Store the 0.25° mean and sub-grid spread |
   | OSCAR currents, final and interim | 1993 to now | 0.2 MB, 1.4 s |
   | CCMP winds, 6-hourly | 1993 to 2026-10 | 0.8 MB, 3 s |
   | SMAP salinity, 8-day | 2015-05 to now | under 0.1 MB, 1.6 s |
   | MODIS-Aqua chlorophyll | 2002-07 to now | the OPeNDAP link returned a web page; find another route |

2. **Open sources:** SMOS salinity (CoastWatch ERDDAP); Argo float files and BGC-Argo from GDAC; INCOIS gridded Argo, value-added, ASCAT and Indian floats; CTD, gliders, XBT, bottles, moorings (including RAMA) and drifters from the Copernicus in-situ history files (check positions); ONI, DMI, IBTrACS; bathymetry.
3. **Copernicus items not yet in `products.yaml`:** ASCAT L3 (Metop-A 2007 to 2021, Metop-B 2019 on), GLORYS static mask and depth.
4. **Processing:** merge tiles (`regrid.combine`), harmonise units and time, flags and masks, cross-check against CDO/xESMF, Argo to 15 levels, Zarr stores, PostGIS tables, DVC snapshot.
5. **Gate:** coverage report, one plot per field, data tests; then merge, tick issue #2, close the milestone, update the README.

### Needs the owner
- Nothing blocks now.
- Optional: INCOIS OMNI moored-buoy data needs a formal request to INCOIS (RAMA moorings are open and will be used).
- If several days of downloading is too slow, a cloud machine (Colab or Kaggle account) could fetch much faster.

## 2. The idea

> **An ocean reconstruction that knows where it can be trusted.**

Reconstruct daily subsurface temperature of the North Indian Ocean at 15 depths from satellite observations, correct it with Argo floats, state a calibrated uncertainty, detect unusual conditions, and explore all of it in 3D. **AquaDepth** is the model, **OceanScope** the platform.

Four things carry it:
1. **Trust layer:** every value has an interval, a skill rating by depth and basin, and a distance to the nearest float.
2. **Observation-aware correction:** Argo pulls the estimate toward reality, fading with distance and age.
3. **Learn from the reanalysis, then correct toward observations:** train on GLORYS, fine-tune on training-period Argo.
4. **Where should the next float go:** a map of where one more observation reduces uncertainty most.

Scientific decisions:
- Predict the anomaly from a training-years climatology, not raw temperature.
- Convert Argo in-situ temperature to potential temperature (TEOS-10) before comparing.
- GLORYS assimilates in-situ profiles, so whole years are held out and it is a reference, not ground truth.
- Penalise vertical-gradient error; do not force temperature to fall with depth (Bay of Bengal inversions are real).
- Simple baselines (climatology, ridge, per-pixel network) are built and reported; they are hard to beat.
- Keep every listed input and measure its value by removing it.

Research questions: does spatial context help; does masked pretraining help; does Argo fine-tuning remove reanalysis bias; does the GNN beat optimal interpolation; are the uncertainty intervals honest.

Paper titles:
- *OceanScope: A Self-Supervised Deep Learning Framework for Satellite-Based Subsurface Ocean Temperature Reconstruction and Uncertainty-Aware 3D Visualization*
- *AquaDepth: An Embedding-Based CNN–Vision Transformer Framework with Graph-Based Observational Correction for Subsurface Ocean Temperature Reconstruction*

**Scope rule:** all of it is built at full capacity. Where two methods compete, both stay selectable and experiments only choose the default. If something blocks, ask the owner; do not cut scope. No deadline: each phase has an exit gate.

## 3. Architecture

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

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Globe, volume, map layers, charts | CesiumJS, Three.js (react-three-fiber), Deck.gl, Plotly |
| Backend | Python, FastAPI |
| Processing | xarray, NumPy, NetCDF4, CDO, xESMF, `gsw`, `argopy` |
| Models | PyTorch, Lightning, PyTorch Geometric (GAT), scikit-learn |
| Uncertainty | Deep ensembles, MC dropout, quantile regression, conformal prediction |
| Explainability | SHAP, attention attribution, integrated gradients (Captum) |
| Storage and tracking | PostgreSQL + PostGIS, Zarr, NetCDF, MLflow, DVC |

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

**Development machine:** RTX 3050 Laptop (4 GB: mixed precision, patch training, gradient accumulation; cloud GPU if a run does not fit), 15 GB RAM (chunked loading), WSL and Docker for CDO, xESMF and PostGIS. Node LTS is still to be installed for Phase 4.

### Data specification
- **Domain:** 5–30°N, 45–105°E, 0.25°, daily; 100 × 240 cells (centres 5.125–29.875, 45.125–104.875).
- **Depths:** 0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m.
- **Demonstration regions:** Bay of Bengal and Arabian Sea.
- **Masks:** land, seafloor, and waters outside the North Indian Ocean.
- **Inputs:** SST (OSTIA, MUR), SSS (SMOS, SMAP), SLA (DUACS), currents (OSCAR), winds (CCMP, ASCAT), day of year, latitude, longitude, ONI, IOD, and a missing-data mask per channel.
- **Honest cadence:** each channel records its real time window; gaps are masked, never filled and called observations.

### Evaluation protocol (fixed before training)

| Split | Years | Used for |
|---|---|---|
| Train | 2010–2020 | Weights, climatology, normalisation, Argo fine-tuning |
| Validation | 2021 | Choosing models |
| Calibration | 2022 | Uncertainty intervals |
| Test | 2023–2024 | Final numbers for frozen models |
| Sealed | 2025 | Near-real-time shift check |

A 30-day gap starts validation, calibration and test.

**Leakage rules, enforced by tests:** no validation, calibration or test date in training or pretraining; climatology and normalisation from training years only; correction floats and scoring floats separated by float ID; no GLORYS- or Argo-derived input, with salinity and SST products audited for in-situ blending.

**Metrics:** RMSE, MAE, bias, correlation (raw and anomaly), R², skill against climatology; by depth, region, monsoon season and year; with and without GNN correction.

## 4. Task checklist

Order: `0 → 1 → 2 → 3 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13`, with 4 (first viewer) alongside 2 and 3.

Each phase is built on a branch `phase/NN`, pushed as work progresses. When its gate passes: merge, tick the issue, close the milestone, update the README status table.

### Phase 0: Setup (done)
- [x] GitHub repository, milestones and issues
- [x] Python 3.12 environment, pinned dependencies, test runner, CUDA PyTorch
- [x] Linux container for CDO and xESMF; PostgreSQL + PostGIS container
- [x] MLflow and DVC
- [x] Owner creates the Copernicus Marine and NASA Earthdata accounts and logs in
- [x] One small sample downloaded from every data source

**Gate:** every source returns a sample and a tensor runs on the GPU.

### Phase 1: OceanData, multisource integration (in progress)
- [ ] One month end to end for every dataset (May 2023)
- [ ] Downloaders with server-side subsetting and resume (Copernicus done; NASA and open sources to do)
- [ ] Unit, coordinate and time harmonisation; quality flags and masks
- [ ] Regridding with CDO / xESMF (own area-weighted regridding done; cross-check to do)
- [ ] Argo: good QC flags, adjusted values, pressure to depth, in-situ to potential temperature, 15 levels without bridging large gaps
- [ ] Backfill all datasets (2010–2025; 1993–2009 surface fields for pretraining) (Copernicus running)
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
- [ ] Physics-informed regularisation: vertical-gradient statistics, physical bounds, agreement with observed SST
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

## 5. Risks

| Risk | Response |
|---|---|
| 4 GB VRAM too small for pretraining or ensembles | Move to a cloud GPU |
| Downloads are slow on this connection | Resumable jobs, core years first; cloud machine if needed |
| Little skill below about 300 m | Show it openly with wide intervals |
| A method loses to its baseline | Keep it available, default to the winner, report it |
| Portal outages | Resumable jobs; mirrors |
| INCOIS or near-real-time feeds change | Versioned readers and coverage checks |
