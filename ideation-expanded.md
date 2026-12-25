# OceanScope + AquaDepth: Expanded Ideation

*Written 25 December 2026. This extends the merged concept. The build order is in [build.md](build.md).*

## 1. Three things to know first

**The two halves match two problem statements.** AquaDepth matches Smart India Hackathon 2026 **PS 26066** (subsurface temperature reconstruction) and OceanScope matches **PS 26067** (3D ocean visualization), both from INCOIS. This comes from an [unofficial compilation](https://sih-2026-explorer-pearl.vercel.app/downloads/01_SIH_2026_MASTER_PROBLEM_STATEMENTS.pdf), which lists an idea deadline of 20 September 2026. The official portal is authoritative. This repository treats the work as a research project.

**The reconstruction alone is not new.** Several public repositories already build CNN or Transformer versions of PS 26066, some with React front ends. "We use a CNN-ViT" will not set this project apart.

**Simple models are hard to beat.** [One public repo](https://github.com/SumanthMamidi-MNS/OceanEmbed) reports the following. It is not peer reviewed and has not been reproduced here.

| RMSE against Argo, 50–200 m, test years 2023–2024 | °C |
|---|---|
| Climatology (no model at all) | 1.52 |
| Ridge regression | 1.38 |
| Their CNN + Transformer | 1.32 |
| Per-pixel neural network | 1.29 |
| GLORYS reanalysis (the training target) | 1.05 |

The same repo reports almost no skill over climatology from about 300 m down, that skill at 50–200 m collapses without sea level as an input, and that masked pretraining was tested and left out.

## 2. The sharpened idea

> **An ocean reconstruction that knows where it can be trusted.**

The product is not only a temperature field. It is a temperature field, corrected by real floats where they exist, with a calibrated confidence range, shown in a viewer that makes the weak areas as visible as the strong ones.

Four things carry the project:

1. **Trust layer.** Every value has an uncertainty, a skill rating for its depth and basin, and a distance to the nearest float.
2. **Observation-aware correction.** Argo profiles pull the estimate toward reality nearby, and the effect fades with distance and age.
3. **Learn from the reanalysis, then correct toward observations.** Train on dense GLORYS fields, then fine-tune on training-period Argo profiles to reduce inherited GLORYS bias. The repo above reports GLORYS running 0.4–0.5 °C warm at 50–200 m, which we will measure ourselves.
4. **"Where should the next float go?"** A map of where one new observation would reduce uncertainty the most. It reuses the correction model, is cheap to compute, and suits a visualization project. It did not appear in the public repositories reviewed.

## 3. Scientific fixes to the original concept

| Topic | Problem | Change |
|---|---|---|
| Argo independence | GLORYS [assimilates in-situ temperature profiles](https://archimer.ifremer.fr/doc/00706/81775/86483.pdf), so keeping some Argo aside does not make it independent of the training target. | Hold out whole years. A model never trained on 2023–2024 GLORYS has not seen those floats. Also report GLORYS-vs-Argo as the reference. |
| Target variable | Predicting raw temperature lets a model score well just by learning that deep water is cold. | Predict the anomaly from a climatology fitted on training years only. |
| Temperature type | GLORYS gives potential temperature; Argo measures in-situ temperature against pressure. | Convert Argo with TEOS-10 (`gsw`) before comparing. |
| Currents input | OSCAR currents are [derived from sea height, wind and SST](https://podaac.jpl.nasa.gov/dataset/OSCAR_L4_OC_FINAL_V2.0), so they add little new information. | Keep them (PS 26066 lists them) and measure their value by removing them. |
| Salinity input | Satellite salinity starts around 2010, is often a multi-day composite, and some products blend in in-situ data. | Pass a "missing" mask, record what each product uses, and repeat the headline result without salinity. |
| Physics constraint | "Temperature must fall with depth" is wrong in the winter Bay of Bengal, which has real temperature inversions. | Penalise errors in the vertical gradient instead of forcing monotonic profiles. |
| Data volume | About 4,000 daily maps that resemble their neighbours is very little for a Vision Transformer. | Hybrid model, augmentation, pretraining on a longer record, and a CNN baseline to compare with. |
| GNN correction | The repo above implies only about 8 test profiles per day in the whole domain. | Build the GNN and also optimal interpolation (the classical method). Both stay selectable; the better one is the default. |
| Validation metric | Correlation on raw temperature is inflated by the seasonal cycle and depth. | Report anomaly correlation and skill against climatology. |
| Domain box | 5–30°N, 45–105°E includes the shallow Persian Gulf and part of the Gulf of Thailand. | Apply basin and seafloor masks. |
| Anomaly detection | Isolation Forest has no ground truth here, and reconstructions smooth out extremes. | Build Z-score, Isolation Forest and autoencoders, add the [standard marine heatwave definition](https://doi.org/10.1016/j.pocean.2015.12.014) (Hobday et al. 2016), take thresholds from the model's own hindcast, and test all against observed events. |
| Tooling | Three renderers can overlap, and xESMF and CDO are awkward on Windows. | Give each renderer its own job (Cesium globe, Deck.gl map layers, Three.js volume). Run xESMF and CDO in a Linux container. |

## 4. New capabilities worth adding

### Derived ocean products

These turn 15 temperature numbers into things a researcher asks for. All can be checked against Argo.

| Product | Meaning | Use |
|---|---|---|
| D20 | Depth of the 20 °C isotherm | Thermocline depth |
| D26 | Depth of the 26 °C isotherm | Warm-layer thickness |
| TCHP | Heat stored above 26 °C | Cyclone intensification research |
| OHC 0–300 m | Upper-ocean heat content | Climate variability |
| Isothermal layer depth | Depth of the near-uniform surface layer | Mixing and barrier-layer studies |

### Features

- **Cyclone replay.** Before, during and after views along [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) storm tracks. Mocha and Biparjoy (2023), Remal and Dana (2024) fall in the test years.
- **Explain this point.** Click a location and see which surface inputs, and which surrounding area, drove the estimate (integrated gradients).
- **Embedding explorer.** A 2D map of the learned ocean states, coloured by season or Indian Ocean Dipole phase. It shows whether the "satellite embeddings" learned anything physical.
- **Data-denial mode.** Switch floats off and watch the correction and uncertainty change.

### Visualization design

- **Globe to find, ocean block to look inside.** The area is about 6,000 km wide but only 1 km deep, so the Cesium globe handles location and a box with adjustable vertical exaggeration handles depth.
- **Uneven depth axis.** Give the top 200 m most of the height.
- **Linked views.** Map, vertical section, profile and time–depth plot all follow one cursor.
- **Honest colour.** Perceptually uniform palettes (`cmocean` thermal for temperature, balance for anomalies). No rainbow.
- **Uncertainty in the picture.** Fade or hatch low-confidence cells, with a side-by-side option.
- **Isotherm surfaces.** Draw D20 and D26 as 3D surfaces inside the block.

## 5. Research questions

Everything compared here gets built and stays available. The rule only decides what the platform uses by default.

| # | Question | Compare | Make it the default if |
|---|---|---|---|
| Q1 | Does spatial context help? | Per-pixel network, CNN, CNN + Transformer | It beats the simpler model by more than the spread between random seeds |
| Q2 | Does masked pretraining help? | With and without | Same rule |
| Q3 | Does Argo fine-tuning remove reanalysis bias? | Before and after | Bias and RMSE against Argo both improve |
| Q4 | Does the GNN beat optimal interpolation? | None, interpolation, GNN | It wins on floats it never saw |
| Q5 | Is the uncertainty honest? | Stated interval vs actual coverage | 90% intervals contain 85–95% of observations |

A negative answer is still a result worth reporting.

## 6. Scope

All of it: the three levels in the original concept, both problem statements, and the additions above. Levels set the build order only. See [docs/traceability.md](docs/traceability.md).

## 7. Titles

Platform paper:

> **OceanScope: A Self-Supervised Deep Learning Framework for Satellite-Based Subsurface Ocean Temperature Reconstruction and Uncertainty-Aware 3D Visualization**

Model paper:

> **AquaDepth: An Embedding-Based CNN–Vision Transformer Framework with Graph-Based Observational Correction for Subsurface Ocean Temperature Reconstruction**

Both claims (self-supervision helps, graph correction helps) are tested in Q2 and Q4. Reword a title if its result comes out negative.
