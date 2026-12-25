# OceanScope + AquaDepth

Read [plan.md](plan.md) first: where things stand, architecture and the task checklist.

## Standing rules
- Build the whole ideation at full capacity. Never drop or simplify a part. If a dataset, account or compute blocks, ask the owner for it.
- Use every dataset in [docs/datasets.md](docs/datasets.md), as much of each as possible. Say which one cannot be obtained.
- Keep downloaded data. Never download something and then delete it. Use online alternatives only if disk space really requires it.
- GitHub: public repo `Infernalspite/oceanscope`. One branch per phase (`phase/NN`), committed and pushed as work progresses. When a gate passes: merge, tick the issue, close the milestone, update the README status table.
- Never commit `.env`, anything under `data/`, credentials, personal names or emails, or local paths. Scan staged files before every commit.
- The owner types all passwords. Never read credential files.

## Working here
- Windows. Python is `.\.venv\Scripts\python.exe`.
- Tests: `.\.venv\Scripts\python.exe -m pytest -q`. Lint: `.\.venv\Scripts\ruff.exe check .`
- Downloads are resumable: `scripts\download.py <provider>`, or `status`. Long ones run in the background; a second copy of a provider refuses to start.
- Keep torch at 2.14.1+cu130 (PyG does not import on newer). The GPU has 4 GB.
- INCOIS over HTTPS needs `truststore`.

## Science rules
- Splits are fixed in `configs/splits.yaml`. No validation, calibration or test date in training, pretraining, climatology or normalisation.
- Gaps are masked, never filled and then called observations.
- GLORYS assimilates in-situ profiles: a reference, not ground truth.

## Keep context lean
- Keep this file short; put detail in `plan.md` or `docs/` and link to it.
- Unused connectors, plugins and skills are switched off in `.claude/settings.local.json`. Turn one on only when a task needs it.
