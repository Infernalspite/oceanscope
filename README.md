# OceanScope, powered by AquaDepth AI

An AI-powered 3D ocean intelligence platform that reconstructs subsurface temperature in the North Indian Ocean from satellite observations, corrects it with Argo floats, states its uncertainty, and makes it explorable in 3D.

*Seeing below the surface with AI.*

> **Current state (25 December 2026):** the code for all phases is written and tested on synthetic data. The real data are still downloading, so **no model has been trained and no result exists yet**. The web viewer has not been compiled.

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

The API is then on `http://127.0.0.1:8000` (its description at `/docs`). The viewer needs Node.js: `npm --prefix web install`, then `npm --prefix web run dev`. With Docker (not yet built or tried): `docker compose --env-file .env -f deploy/docker-compose.yml up -d app`.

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
| 4 | First 3D viewer | Code written; viewer not compiled | `phase/04` | [#5](https://github.com/Infernalspite/oceanscope/issues/5) |
| 5 | Satellite embeddings and reconstruction research | Code built; experiments not run | `phase/05` | [#6](https://github.com/Infernalspite/oceanscope/issues/6) |
| 6 | Argo GNN correction | Code built; gate not run | `phase/06` | [#7](https://github.com/Infernalspite/oceanscope/issues/7) |
| 7 | Uncertainty estimation | Code built; gate not run | `phase/07` | [#8](https://github.com/Infernalspite/oceanscope/issues/8) |
| 8 | Explainability | Code built; gate not run | `phase/08` | [#9](https://github.com/Infernalspite/oceanscope/issues/9) |
| 9 | OceanAnomaly | Code built; gate not run | `phase/09` | [#10](https://github.com/Infernalspite/oceanscope/issues/10) |
| 10 | OceanTime | Code built; gate not run | `phase/10` | [#11](https://github.com/Infernalspite/oceanscope/issues/11) |
| 11 | OceanVerse full platform | Services built; viewer and container not built | `phase/11` | [#12](https://github.com/Infernalspite/oceanscope/issues/12) |
| 12 | Extensions and deployment | Code built; gate not run | `phase/12` | [#13](https://github.com/Infernalspite/oceanscope/issues/13) |
| 13 | Evaluation, paper and release | Tools and drafts built; nothing released | `phase/13` | [#14](https://github.com/Infernalspite/oceanscope/issues/14) |

Outputs are research support, not operational forecasts or advisories.
