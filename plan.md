# OceanScope + AquaDepth: plan

The one live document: where things stand, the idea, the architecture and the task checklist. Tick boxes here.

Detail: [ideation-expanded.md](ideation-expanded.md) (reasoning), [docs/datasets.md](docs/datasets.md) (every dataset), [docs/traceability.md](docs/traceability.md) (ideation item to phase), [docs/setup.md](docs/setup.md) (environment).

## 1. Where things stand (26 December 2026)

**Read this first in a new session.**

### Built
Code for phases 1 to 13 is written and pushed, one branch per phase (`phase/01` to `phase/13`, each containing the ones before; `phase/13` is the newest). It is tested on a small synthetic ocean. **No phase gate after Phase 0 has passed**, so nothing is merged into `main` and no issue is ticked. Phase 3 has been tried once on real data and missed (below); the later gates have not been run. `main` is what the GitHub page shows first, so that page still describes Phase 0 only.

Checked on 25 December:
- Whole test suite in the project, with real data present: 139 passed, 1 skipped. Two leaks between test files were fixed on the way (`tests/conftest.py`).
- The real stores and the Argo table pass the checks in `tests/test_data.py`.
- A first real operating cycle fetched the recent Copernicus and Argo days and built the near-real-time stores. It stopped at the cube step (no training statistics yet; the code already skips that) and showed that NASA and SMOS days would never have been fetched (fixed, with one real day of each feed tried).
- The data service and its map output (WMS) work on real GLORYS data for 2022.
- The viewer (`web/`) type-checks, builds, and was exercised in a browser on real GLORYS, OSTIA, Argo and cyclone data: globe, 3D block, volume, isotherm, map, profiles, section, cyclone impact, next float and all three tours. Fixed on the way: tour mode and the assistant crashed newer browsers, floats drew as huge black discs on the map, map and block were cropped in narrow windows.

Not yet built or checked:
- Viewer frame rate (the Phase 4 gate) is not measured. It has no automated tests.
- Not tried in the viewer for lack of data or a model: AquaDepth source, trust and uncertainty layers, anomaly maps, currents below the surface, glider, CTD and BGC markers, uploads, the assistant.
- The Docker image (`deploy/platform/Dockerfile`) has never been built.
- The ocean assistant is tested with a scripted stand-in, not a real language model: no API key.

### Running
Downloads, in the background, all resumable (a second copy of a provider refuses to start; progress in `data/logs/<provider>.log`). The full Copernicus record will take weeks on this connection; the 2016 to 2021 blocks come first.

```powershell
.\.venv\Scripts\python.exe scripts\download.py status
```
```powershell
.\.venv\Scripts\python.exe scripts\download.py copernicus
```

Providers: `copernicus`, `inputs`, `nasa`, `mur`, `ascat`, `open`, `smos`, `incois`. Keep the laptop plugged in; ask Claude to keep it awake during long downloads. What is on disk: `reports/provenance.md`.

On 25 December: `inputs` finished (223 files) and `smos` finished (198 files, after one retry); the `mur` download was stopped and is left off (start it again only when a task needs MUR).

**Disk (25 December): the full record fits on this laptop.** 123 GB free as Windows shows it; roughly 60 GB more is expected, counting preparation of the pretraining years (a rough figure: several datasets have no file yet to measure). Downloads stop on their own at 25 GB free. INCOIS, Argo and SMOS files are now held NTFS-compressed (same bytes to every reader), which saved about 19 GB. Cloud or external storage is not needed for now.

The real data is prepared for 2010 to 2026 (`data/processed/`, `data/cache/`), with statistics from all 4,018 training days. Only Copernicus ocean colour has no training data yet.

Observation tables are built from the finished downloads (26 December): Argo 138,114 profiles, INCOIS floats 45,496, moorings 71,400 daily profiles, XBT 129,865, CTD 6,947, bottle 8,717, glider 7,903, BGC-Argo 13,683, and daily surface means from drifters and ship intakes. Training and scoring use none of the ship, mooring or glider tables. The surface tables now drop temperatures outside 15–36 °C and salinities outside 2–43, as the profile tables do. Downloaded but read by nothing yet: ship-borne current profiles (ADCP, about 187,000 records in the area).

Baselines on real data (RMSE in °C against 2021 Argo, 3,555 profiles from 89 floats; surface / 50-200 m): climatology 0.68 / 1.31, ridge 0.42 / 1.07, LightGBM 0.46 / 1.01, per-pixel network 0.47 / 1.04; GLORYS, which has the floats assimilated, 0.40 / 0.98. Full tables: `reports/baselines.md`.

**First AquaDepth CNN on real data (26 December, `reports/cnn.md`):** one seed, 30 epochs, 50 minutes on the 4 GB card: 0.44 / 1.08. **Phase 3 not passed:** 1.082 against ridge's 1.073 at 50-200 m (17.5% below climatology, so that half holds). Two things hold it back. It overfits: the score against GLORYS on 2021 was best at epoch 3 and stayed worse while the training loss kept falling. And it copies GLORYS's warm bias: +0.35 °C against the floats at 50-200 m (GLORYS +0.34, ridge +0.22); the error around that bias, 1.03 °C, is already smaller than ridge's 1.05 °C.

**Two networks averaged (27 December, `reports/cnn_average.md`):** a second copy (`cnn_short`, seed 1, 10 epochs, best after the first) scores 1.087; the mean of the two scores 1.075, 18.0% below climatology and still 0.0017 above ridge: **not passed**. What separates them is bias: +0.34 °C against ridge's +0.22, while the error around the bias is 1.02 °C against ridge's 1.05. Neither network improves on 2021 after its third epoch.

A saved model is refused once the input scaling has changed (new data in the training years), so fit baselines and networks after the same preparation. `prepare.py` and `train.py` refit the scaling when new data has arrived; `baselines.py` does not.

**GLORYS reads warmer than the floats at 100 m, and the gap widens:** +0.28 °C in 2016 (91 floats), +0.33 in 2019 (63), +0.50 in 2021 (66). It is smaller in floats first seen from 2019 (+0.42 in 2021, against +0.66 in older ones) but does not go away, so ageing float sensors are at most part of it. An earlier figure of +0.79 came from a partly downloaded float set. The processing is not the cause: converted values match a native-resolution GLORYS file within 0.04 °C on average in every year. The float correction of Phase 6 is meant for this kind of error.

Daily operation (`scripts/operate.py`) does not fetch MUR, chlorophyll or ASCAT, so those inputs are masked for recent days. MODIS chlorophyll is published about seven months late; SMOS is very sparse over this ocean.

### Next, in order
1. Get the CNN past Phase 3, which means below 1.073 °C at 50-200 m. Candidates: correct the warm bias with floats of the training years, giving ridge the same correction so that the comparison stays fair; add more seeds to the average (`train.py cnn --average ...`); regularise (the CNN has no dropout or input noise). Every attempt so far is judged on 2021, so a narrow pass there means little; 2023-2024 stays untouched. When the GPU is busy, set `CUDA_VISIBLE_DEVICES=-1` for `baselines.py`: its neural baseline takes the GPU otherwise.
2. Run the gates phase by phase (`scripts/reproduce.py --list`), then merge, tick the issue, close the milestone and update the README for each that passes.
3. Measure the viewer's frame rate, then check it in the container.
4. `scripts/release.py freeze`, then `test`, then once `sealed --open-sealed`; `paper/build.py`.

### Needs the owner
- **Permission to pull the Docker base images** (`node:24-slim`, `python:3.12-slim`), to build the container.
- **An LLM API key** in `.env` (`ANTHROPIC_API_KEY`), for the assistant.
- **Faster data or more compute**, if weeks of downloading is too slow: a cloud machine with a GPU.
- Optional: INCOIS OMNI moored-buoy data needs a formal request to INCOIS (RAMA moorings are open and are used).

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
src/oceanops/       daily near-real-time operation
web/                OceanVerse frontend
deploy/             Docker Compose, scheduled ingestion
tests/              unit and leakage tests
paper/              manuscript, figures
data/               git-ignored
```

**Development machine:** RTX 3050 Laptop (4 GB: mixed precision, patch training, gradient accumulation; cloud GPU if a run does not fit), 15 GB RAM (chunked loading), WSL and Docker for CDO, xESMF and PostGIS. Node LTS builds the viewer.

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

A ticked box means built and tested (on synthetic data where it needs a model). A phase is complete only when its gate passes on real data.

Each phase is built on a branch `phase/NN`, pushed as work progresses. When its gate passes: merge, tick the issue, close the milestone, update the README status table.

### Phase 0: Setup (done)
- [x] GitHub repository, milestones and issues
- [x] Python 3.12 environment, pinned dependencies, test runner, CUDA PyTorch
- [x] Linux container for CDO and xESMF; PostgreSQL + PostGIS container
- [x] MLflow and DVC
- [x] Owner creates the Copernicus Marine and NASA Earthdata accounts and logs in
- [x] One small sample downloaded from every data source

**Gate:** every source returns a sample and a tensor runs on the GPU.

### Phase 1: OceanData, multisource integration (data still downloading)
- [ ] One month end to end for every dataset (May 2023)
- [x] Downloaders with server-side subsetting and resume
- [x] Unit, coordinate and time harmonisation; quality flags and masks
- [x] Area-weighted regridding, cross-checked against CDO and xESMF
- [x] Argo: good QC flags, adjusted values, pressure to depth, in-situ to potential temperature, 15 levels without bridging large gaps
- [ ] Backfill all datasets (2010–2025; 1993–2009 surface fields for pretraining) (running)
- [x] INCOIS gridded Argo, value-added products and Indian floats ingested
- [x] Gliders, CTD and BGC-Argo ingested
- [ ] Zarr/NetCDF stores, PostGIS tables, DVC snapshot

**Gate:** coverage report for every dataset and year, one plot per field, data tests pass.

### Phase 2: ModelMatch and baselines
- [x] Metrics, splits and report generator
- [x] Climatology, ridge regression, LightGBM, per-pixel neural network
- [ ] GLORYS and ARMOR3D scored against Argo as references

**Gate:** one command regenerates the baseline table.

### Phase 3: AquaDepth CNN baseline
- [x] CNN with depth-wise regression heads for all 15 levels
- [x] Masked, area-weighted loss on anomalies plus a vertical-gradient term
- [ ] Evaluation against 2021 Argo and GLORYS

**Gate:** at 50–200 m, at least 10% lower RMSE than climatology, and lower than ridge.

### Phase 4: OceanScope first viewer
- [x] FastAPI service for volumes, profiles, sections and Argo
- [x] 3D temperature block, depth slider, date picker, vertical section
- [x] Argo markers with click-through profiles
- [x] Starts on GLORYS; AquaDepth plugs in after Phase 3

**Gate:** 30 fps or better on this laptop; profile clicks work.

### Phase 5: Satellite embeddings and reconstruction research
- [x] Hybrid CNN–ViT encoder with a compact latent embedding
- [x] Masked-autoencoder pretraining on 1993–2020 surface fields
- [ ] **Experiment 1:** CNN vs CNN–ViT vs pretrained CNN–ViT, against Argo, 3 seeds
- [x] Monsoon, ONI and IOD conditioning
- [x] Physics-informed regularisation: vertical-gradient statistics, physical bounds, agreement with observed SST
- [x] Fine-tuning on training-period Argo to reduce reanalysis bias
- [ ] Input studies: OSTIA vs MUR (plus sub-grid SST fronts), SMOS vs SMAP, CCMP vs ASCAT (plus wind-stress curl), chlorophyll, each variable removed, 7 and 30 days of history

**Gate:** results for every experiment recorded; default model frozen.

### Phase 6: Argo GNN residual correction
- [x] Match profiles by date and location; compute out-of-sample residuals
- [x] Graph of observations and grid cells; Graph Attention Network in PyTorch Geometric
- [x] Correction weighted by observation quality, distance, age and uncertainty
- [x] Optimal-interpolation baseline
- [ ] **Experiment 2:** satellite only vs interpolation vs GNN, by distance from floats

**Gate:** all three compared on unseen 2021 floats; the best is the default.

### Phase 7: Uncertainty estimation
- [x] Deep ensemble, MC dropout, quantile regression
- [x] Conformal calibration by depth and basin on 2022 Argo
- [x] Trust layer: interval, skill at that depth, distance to nearest float
- [ ] **Experiment 3:** predicted uncertainty against actual error

**Gate:** 90% intervals cover 85–95% of held-out observations.

### Phase 8: Explainability
- [x] SHAP on the input variables
- [x] Attention attribution for the ViT and GAT
- [x] "Explain this point" with integrated gradients
- [x] Embedding explorer by season and IOD phase

**Gate:** explanations for test cases are consistent across seeds and methods, or the disagreement is documented.

### Phase 9: OceanAnomaly
- [x] Z-score detector
- [x] Isolation Forest (multivariate)
- [x] Spatio-temporal autoencoder
- [x] Marine heatwaves, surface and subsurface (Hobday definition)
- [x] Subsurface warming, thermocline anomalies, unusual vertical gradients, departures from history
- [x] Uncertainty and data-coverage gating, so a poorly observed area is not flagged as an event

**Gate:** detectors compared on events seen in Argo and INCOIS data.

### Phase 10: OceanTime, history and applications
- [x] D20, D26, TCHP, ocean heat content, isothermal and mixed layer depth
- [x] Historical and monsoon comparisons; thermal structure analysis
- [x] Pre- and post-cyclone analysis and replay (IBTrACS)
- [x] Fisheries thermal indicators and marine heatwave research indicators
- [x] Regional reports and data downloads
- [x] Next-float map and data-denial study
- [x] Every output labelled research support, not an operational advisory

**Gate:** derived products checked against Argo and INCOIS value-added products.

### Phase 11: OceanVerse, full 3D platform
- [x] Cesium globe of the North Indian Ocean
- [x] Temperature volume, 15-level depth slider, vertical slicing, isotherm surfaces
- [ ] Surface and depth-wise currents
- [x] Daily and historical time navigation and animation
- [ ] Parameter selection: temperature, salinity, chlorophyll, currents and new variables
- [ ] Source switch: AquaDepth, GLORYS, climatology, differences
- [ ] Uncertainty overlay, trust layer, anomalies
- [ ] Argo, glider, CTD and BGC overlays with profile charts and timestamps
- [x] Colour-bar editor (palette, range, linear/log), opacity, vertical exaggeration
- [x] Plug-in readers for NetCDF and delimited text
- [x] CF export, OPeNDAP, OGC WMS/WCS
- [x] Public outreach mode with guided tours

**Gate:** every viewer row in the traceability table works in a clean container.

### Phase 12: Extensions
- [x] Continuous-depth temperature prediction
- [x] Subsurface salinity reconstruction
- [x] Chlorophyll reconstruction (surface and subsurface, checked with BGC-Argo)
- [x] Natural-language ocean assistant that answers from platform data
- [x] Operational near-real-time ingestion and daily inference
- [ ] Deployment with Docker Compose

**Gate:** each extension passes its own validation; a scheduled run completes unattended.

### Phase 13: Evaluation, paper and release
- [ ] Frozen models on test 2023–2024, then the sealed 2025 check
- [ ] Paper for the platform and for AquaDepth
- [x] Model card, data provenance, demo script, SDG 14 framing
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
