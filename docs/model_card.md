# Model card: AquaDepth

**Status: no released model yet.** Nothing has been trained on the full real data. This card describes what will be released; the numbers will come from `reports/final_test_summary.md` once the release is frozen.

## What it is

- Input: daily satellite surface fields on a 0.25° grid with a missing-data mask per channel, day of year, the Niño 3.4 and Dipole Mode indices, position and sea-floor depth.
- Output: potential temperature at 15 depths from 0 to 1000 m, with a calibrated 90% interval.
- Area: 5–30°N, 45–105°E.
- Families: a convolutional encoder–decoder and a hybrid CNN–ViT (optionally pretrained); the experiments choose the default. A float correction (graph attention network or optimal interpolation) may be applied on top.

## Intended use

Research and teaching about the subsurface structure of the North Indian Ocean: exploring, comparing with observations, and as an input to further studies.

**Not for** operational forecasting, warnings, navigation, fisheries or other management decisions, or any use where a wrong value could harm someone. For official information use INCOIS and the India Meteorological Department.

## Training and evaluation data

Trained on GLORYS12V1 reanalysis (2010–2020), fine-tuned on Argo floats of the same years; validated on 2021, intervals calibrated on 2022, tested on 2023–2024; 2025 is read once. Sources: [data_provenance.md](data_provenance.md).

## How to judge a value

The platform shows, next to each estimate: the interval, the skill at that depth in that basin against validation floats, the share of surface inputs observed, and the distance and age of the nearest float.

## Known limitations

- The target is a reanalysis with errors of its own.
- The surface says little about the deep ocean: expect little skill below about 300 m.
- Coasts and marginal seas have fewer observations and larger satellite errors.
- Near-real-time inputs differ from the delayed-mode products used in training.
- Rare events are under-represented; an extreme may be underestimated.
- Heatwave thresholds rest on an 11-year baseline.

## The assistant

The platform's question answering uses a commercial language model through its API. It is told to answer only from platform data and shows which lookups it made, but its wording can still be wrong. It can only read.
