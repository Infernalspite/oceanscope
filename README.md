# OceanScope, powered by AquaDepth AI

An AI-powered 3D ocean intelligence platform that reconstructs subsurface temperature in the North Indian Ocean from satellite observations, corrects it with Argo floats, states its uncertainty, and makes it explorable in 3D.

*Seeing below the surface with AI.*

> **Current state (25 December 2026):** the code for all phases is written. Simple baselines are fitted on real data ([reports/baselines.md](reports/baselines.md)); **the AquaDepth network is not trained yet**. The web viewer builds and runs on real data. The full record is still downloading.

## Run it

Set up as in [docs/setup.md](docs/setup.md). Then:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```powershell
.\.venv\Scripts\python.exe scripts\reproduce.py --list
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --port 8000
```

The API is then on `http://127.0.0.1:8000` (its description at `/docs`). The viewer needs Node.js. Build it, and the service serves it at the same address (restart the service after the first build):

```powershell
npm --prefix web install
```

```powershell
npm --prefix web run build
```

While changing the viewer, `npm --prefix web run dev` serves it on port 5173 instead; set `OCEANSCOPE_API` if the service is not on port 8000. With Docker (not yet built or tried): `docker compose --env-file .env -f deploy/docker-compose.yml up -d app`.

## Documents

- [plan.md](plan.md): where things stand, architecture and task checklist
- [docs/setup.md](docs/setup.md): how to set up the environment
- [docs/datasets.md](docs/datasets.md): every dataset, coverage and access
- [docs/data_provenance.md](docs/data_provenance.md): terms and processing of each source
- [docs/model_card.md](docs/model_card.md): what the model is for, and what it is not
- [docs/reproduce.md](docs/reproduce.md): rebuilding from a fresh clone
- [docs/demo.md](docs/demo.md): demonstration script
- [docs/sdg14.md](docs/sdg14.md): relation to Sustainable Development Goal 14
- [docs/traceability.md](docs/traceability.md): ideation items mapped to phases
- [ideation-expanded.md](ideation-expanded.md): concept, scientific decisions, research questions
- [paper/](paper/): the two paper drafts, results still empty

## Status

No gate after Phase 0 has been run on real data. Each branch contains the ones before it.

| Phase | Name | Status | Branch | Tracking |
|---|---|---|---|---|
| 0 | Setup | Done | `main` | [#1](https://github.com/Infernalspite/oceanscope/issues/1) |
| 1 | OceanData: multisource integration | Code built; data downloading | `phase/01` | [#2](https://github.com/Infernalspite/oceanscope/issues/2) |
| 2 | ModelMatch and baselines | Code built; gate not run | `phase/02` | [#3](https://github.com/Infernalspite/oceanscope/issues/3) |
| 3 | AquaDepth CNN baseline | Code built; gate not run | `phase/03` | [#4](https://github.com/Infernalspite/oceanscope/issues/4) |
| 4 | First 3D viewer | Works on real data; frame rate not measured | `phase/04` | [#5](https://github.com/Infernalspite/oceanscope/issues/5) |
| 5 | Satellite embeddings and reconstruction research | Code built; experiments not run | `phase/05` | [#6](https://github.com/Infernalspite/oceanscope/issues/6) |
| 6 | Argo GNN correction | Code built; gate not run | `phase/06` | [#7](https://github.com/Infernalspite/oceanscope/issues/7) |
| 7 | Uncertainty estimation | Code built; gate not run | `phase/07` | [#8](https://github.com/Infernalspite/oceanscope/issues/8) |
| 8 | Explainability | Code built; gate not run | `phase/08` | [#9](https://github.com/Infernalspite/oceanscope/issues/9) |
| 9 | OceanAnomaly | Code built; gate not run | `phase/09` | [#10](https://github.com/Infernalspite/oceanscope/issues/10) |
| 10 | OceanTime | Code built; gate not run | `phase/10` | [#11](https://github.com/Infernalspite/oceanscope/issues/11) |
| 11 | OceanVerse full platform | Viewer and services run; container not built | `phase/11` | [#12](https://github.com/Infernalspite/oceanscope/issues/12) |
| 12 | Extensions and deployment | Code built; gate not run | `phase/12` | [#13](https://github.com/Infernalspite/oceanscope/issues/13) |
| 13 | Evaluation, paper and release | Tools and drafts built; nothing released | `phase/13` | [#14](https://github.com/Infernalspite/oceanscope/issues/14) |

Outputs are research support, not operational forecasts or advisories.
