# AquaDepth: An Embedding-Based CNN–Vision Transformer Framework with Graph-Based Observational Correction for Subsurface Ocean Temperature Reconstruction

*Draft. Result sections are filled from `reports/` by `python paper/build.py`; a section that says "not run yet" has no numbers behind it.*

## Abstract

Satellites observe the ocean surface every day; the subsurface is sampled only where a profiling float happens to surface. AquaDepth reconstructs daily temperature of the North Indian Ocean (5–30°N, 45–105°E, 0.25°) at 15 depths from 0 to 1000 m from satellite surface fields. A hybrid convolutional and transformer encoder, optionally pretrained by masked autoencoding, predicts the anomaly from a training-period climatology; a graph attention network then corrects the field toward recent Argo profiles; conformally calibrated intervals state how far each value can be relied on. All choices are made on 2021, intervals are calibrated on 2022, frozen models are scored on 2023–2024, and 2025 is read once.

## 1. Introduction

Subsurface heat shapes monsoon onset, cyclone intensification and marine heatwaves, yet in the North Indian Ocean it is observed sparsely. Statistical and machine-learning methods have estimated subsurface temperature from surface observations [1–4]. Three questions are usually left open and are tested here: whether spatial context and self-supervised pretraining help against simple baselines; whether a learned correction toward floats beats optimal interpolation; and whether the stated uncertainty matches the errors actually made.

## 2. Data

Inputs are daily surface fields on the 0.25° grid: sea surface temperature (OSTIA [5] and MUR [6], with MUR sub-grid fronts and spread), salinity (SMOS and SMAP), sea level and geostrophic velocity (DUACS [7]), surface currents (OSCAR [8]), winds and wind-stress curl (CCMP [9] and ASCAT), chlorophyll, day of year, the Niño 3.4 and Dipole Mode indices, position and sea-floor depth. Each channel carries a mask; gaps are not filled. The training target is GLORYS12V1 potential temperature [10]. Argo profiles [11] are converted to potential temperature (TEOS-10 [12]) and interpolated to the 15 levels without bridging large gaps. The full list of datasets and products is in `docs/datasets.md`, and what was actually used is in section 8.

GLORYS12 assimilates in-situ profiles. It is therefore a reference, not ground truth, and whole years are held out.

## 3. Methods

**Target.** The network predicts the anomaly from a per-cell annual cycle (mean and three harmonics) fitted on 2010–2020 only, normalised by depth. Predicting anomalies removes the seasonal cycle that a model could otherwise score well by memorising.

**Baselines.** Climatology; ridge regression; gradient-boosted trees; a per-cell neural network.

**Convolutional model.** A three-scale encoder–decoder with a small regression head for each depth.

**Hybrid model.** A convolutional stem reduces the maps to one-degree tokens; transformer blocks [13] let every token see the whole basin; each token passes through a 64-value bottleneck, the embedding of the satellite state. Season and climate indices modulate the transformer (FiLM [14]). In the pretrained variant the encoder first learns to rebuild hidden blocks of the surface fields [15] on all days up to the end of 2020.

**Loss.** Area-weighted squared error of the normalised anomaly over cells and depths with a target, plus the error of the temperature step between neighbouring depths. Temperature is not forced to decrease with depth, because Bay of Bengal inversions are real. Optional physics terms keep the statistics of vertical steps, physical bounds and agreement with observed surface temperature.

**Fine-tuning.** A few low-rate epochs at the positions of training-period Argo floats, excluding the floats reserved for scoring.

**Float correction.** Residuals (observed minus reconstructed) of recent profiles are nodes of a graph with the cells to be corrected; a graph attention network [16] passes information along edges that carry distance, age and depth information, and its output fades to zero away from observations. The comparison is optimal interpolation [17]. Training residuals are cross-fitted so that they look like residuals of unseen years.

**Uncertainty.** A five-member deep ensemble [18], Monte Carlo dropout [19] and quantile regression, each made conformal [20] on 2022 floats, separately by depth and basin. The members follow the training recipe of the model in use. The sharpest method whose intervals are honest is kept.

**Explanation.** Integrated gradients [21] and SHAP values [22] over the input channels, attention rollout [23], and comparison across random starts.

## 4. Evaluation protocol

| Split | Years | Used for |
|---|---|---|
| Train | 2010–2020 | weights, climatology, normalisation, fine-tuning |
| Validation | 2021 | choosing models |
| Calibration | 2022 | uncertainty intervals |
| Test | 2023–2024 | final numbers for frozen models |
| Sealed | 2025 | near-real-time shift check, read once |

The first 30 days of validation, calibration and test are left out. Floats used by the correction and floats used to score it are separated by float identifier. Metrics: RMSE, MAE, bias, correlation, R² and skill against climatology, by depth, region, monsoon season, year and distance to the nearest float.

The gate for the reconstruction is set in advance: at 50–200 m, at least 10% lower RMSE than climatology, and lower than ridge regression.

## 5. Results

### 5.1 Baselines (validation year)

<!-- begin:baselines -->
*Not run yet (`reports/baselines.md` does not exist).*
<!-- end:baselines -->

### 5.2 Spatial context, pretraining and input studies

<!-- begin:experiments -->
*Not run yet (`reports/experiments.md` does not exist).*
<!-- end:experiments -->

### 5.3 Correction toward floats

<!-- begin:experiment2 -->
*Not run yet (`reports/experiment2.md` does not exist).*
<!-- end:experiment2 -->

### 5.4 Uncertainty

<!-- begin:experiment3 -->
*Not run yet (`reports/experiment3.md` does not exist).*
<!-- end:experiment3 -->

### 5.5 Explanations

<!-- begin:explanations -->
*Not run yet (`reports/explanations.md` does not exist).*
<!-- end:explanations -->

### 5.6 Frozen models on the test years

<!-- begin:final_test_summary -->
*Not run yet (`reports/final_test_summary.md` does not exist).*
<!-- end:final_test_summary -->

### 5.7 Sealed year

<!-- begin:final_sealed_summary -->
*Not run yet (`reports/final_sealed_summary.md` does not exist).*
<!-- end:final_sealed_summary -->

## 6. Further quantities

Salinity and chlorophyll are reconstructed by the same convolutional network and judged against Argo and BGC-Argo; temperature at arbitrary depths comes from a small decoder that is checked by leaving a level out of its training.

<!-- begin:extensions -->
*Not run yet (`reports/extensions.md` does not exist).*
<!-- end:extensions -->

<!-- begin:continuous_depth -->
*Not run yet (`reports/continuous_depth.md` does not exist).*
<!-- end:continuous_depth -->

## 7. Limitations

- The target is a reanalysis with its own errors; only the float comparisons are independent of it, and floats it assimilated are not fully independent either.
- Surface observations carry little information about the deep ocean; skill below about 300 m is expected to be small and is reported as it is.
- Salinity satellites have coarse resolution and large gaps near coasts.
- The evaluation covers a few years; rare events are few.
- Near-real-time inputs differ from the delayed-mode products used in training; the sealed year measures part of that shift.

## 8. Data and code availability

Code: the public repository `Infernalspite/oceanscope`. Data are open or free with registration from Copernicus Marine, NASA PO.DAAC and OB.DAAC, NOAA, INCOIS and the Argo GDAC. `docs/reproduce.md` lists the steps.

<!-- begin:provenance -->
Counted 2026-12-25 from the download folders. Dates are those written in file and folder names (a multi-day block shows its ends); files without a date in the name, such as one file per float, leave them empty.

| Source | Product | Files | Size (GB) | First | Last |
|---|---|---|---|---|---|
| argo | Argo GDAC float files | 286 | 0.81 |  |  |
| ascat | cmems_obs-wind_glo_phy_my_l3-metopa-ascat-asc-0.25deg_P1D-i, cmems_obs-wind_glo_phy_my_l3-metopa-ascat-des-0.25deg_P1D-i, cmems_obs-wind_glo_phy_my_l3-metopb-ascat-asc-0.25deg_P1D-i, cmems_obs-wind_glo_phy_my_l3-metopb-ascat-des-0.25deg_P1D-i | 59 | 0.14 | 2010-01 | 2014-11 |
| bathymetry | NOAA ETOPO 2022 | 1 | 0.02 | 2022 | 2022 |
| ccmp | CCMP_WINDS_10M6HR_L4_V3.1 | 1,048 | 0.46 | 2019 | 2021-12-31 |
| dmi | NOAA PSL Dipole Mode Index | 1 | 0.00 |  |  |
| duacs | cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D | 80 | 1.43 | 2005-05-26 | 2026-05-15 |
| glorys_native | GLORYS12V1 at native resolution | 1 | 0.19 | 2015-10-19 | 2021-06-30 |
| glorys_static | cmems_mod_glo_phy_my_0.083deg_static | 1 | 0.00 |  |  |
| glorys_thetao | cmems_mod_glo_phy_my_0.083deg_P1D-m | 186 | 1.02 | 2015-10-17 | 2026-11-24 |
| ibtracs | NOAA NCEI IBTrACS, North Indian | 1 | 0.03 |  |  |
| incois | INCOIS ERDDAP grids and Indian floats | 116 | 2.95 | 2001 | 2026 |
| modis_chl | MODISA_L3m_CHL | 1,047 | 0.10 | 2019 | 2021-12-31 |
| mur | MUR-JPL-L4-GLOB-v4.1 | 855 | 0.07 | 2019 | 2021-12-31 |
| oni | NOAA CPC Oceanic Nino Index | 1 | 0.00 |  |  |
| oscar | OSCAR_L4_OC_FINAL_V2.0 | 1,048 | 0.10 | 2019 | 2021-12-31 |
| ostia | METOFFICE-GLO-SST-L4-REP-OBS-SST | 64 | 1.69 | 2006-02-22 | 2022-05-28 |
| ostia_nrt | METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2 | 1 | 0.00 | 2026-12-23 | 2026-12-23 |
| smap | SMAP_JPL_L3_SSS_CAP_8DAY-RUNNINGMEAN_V5 | 1,049 | 0.06 | 2019 | 2021-12-31 |
| smos | NOAA CoastWatch noaacwSMOSsssDaily | 135 | 0.40 | 2010-06 | 2021-08 |
| wind_l4 | cmems_obs-wind_glo_phy_my_l4_0.125deg_PT1H | 1 | 0.00 | 2026-01-28 | 2026-08-21 |

Total: 5,981 files, 9.5 GB.
<!-- end:provenance -->

## References

*To be checked against publisher records before submission.*

1. Guinehut, S., et al. (2012). High resolution 3-D temperature and salinity fields derived from in situ and satellite observations. *Ocean Science* 8, 845–857.
2. Su, H., et al. (2015). Estimation of subsurface temperature anomaly in the Indian Ocean during recent global surface warming hiatus from satellite measurements: a support vector machine approach. *Remote Sensing of Environment* 160, 63–71.
3. Buongiorno Nardelli, B. (2020). A deep learning network to retrieve ocean hydrographic profiles from combined satellite and in situ measurements. *Remote Sensing* 12, 3151.
4. Meng, L., et al. (2022). Reconstructing high-resolution ocean subsurface and interior temperature and salinity anomalies from satellite observations. *IEEE Transactions on Geoscience and Remote Sensing* 60.
5. Good, S., et al. (2020). The current configuration of the OSTIA system. *Remote Sensing* 12, 720.
6. Chin, T. M., Vazquez-Cuervo, J., Armstrong, E. M. (2017). A multi-scale high-resolution analysis of global sea surface temperature. *Remote Sensing of Environment* 200, 154–169.
7. Taburet, G., et al. (2019). DUACS DT2018: 25 years of reprocessed sea level altimetry products. *Ocean Science* 15, 1207–1224.
8. Bonjean, F., Lagerloef, G. S. E. (2002). Diagnostic model and analysis of the surface currents in the tropical Pacific Ocean. *Journal of Physical Oceanography* 32, 2938–2954.
9. Atlas, R., et al. (2011). A cross-calibrated, multiplatform ocean surface wind velocity product. *Bulletin of the American Meteorological Society* 92, 157–174.
10. Lellouche, J.-M., et al. (2021). The Copernicus global 1/12° oceanic and sea ice GLORYS12 reanalysis. *Frontiers in Earth Science* 9.
11. Argo. Argo float data and metadata from the Global Data Assembly Centre. SEANOE, doi:10.17882/42182.
12. IOC, SCOR, IAPSO (2010). *The international thermodynamic equation of seawater – 2010.* UNESCO.
13. Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: transformers for image recognition at scale. *ICLR*.
14. Perez, E., et al. (2018). FiLM: visual reasoning with a general conditioning layer. *AAAI*.
15. He, K., et al. (2022). Masked autoencoders are scalable vision learners. *CVPR*.
16. Veličković, P., et al. (2018). Graph attention networks. *ICLR*.
17. Bretherton, F. P., Davis, R. E., Fandry, C. B. (1976). A technique for objective analysis and design of oceanographic experiments applied to MODE-73. *Deep-Sea Research* 23, 559–582.
18. Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
19. Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
20. Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
21. Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML*.
22. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
23. Abnar, S., Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL*.
