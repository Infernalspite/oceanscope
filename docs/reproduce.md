# Reproducing from a fresh clone

1. Follow [setup.md](setup.md): Python environment, `.env`, Docker services, Copernicus Marine and NASA Earthdata accounts.
2. Run the pipeline. It can be stopped at any time and continued with `--from`.

```powershell
.\.venv\Scripts\python.exe scripts\reproduce.py --list
```

```powershell
.\.venv\Scripts\python.exe scripts\reproduce.py
```

3. Compare `reports/final_test_summary.md` with the committed one.

## What to expect

- Downloads are large and slow; they are the longest step.
- Training on a GPU is not bit-for-bit repeatable. Expect small differences in the third decimal of RMSE, not in conclusions.
- Providers reprocess data. `reports/provenance.md` records what was held.
- The release manifest `reports/release.json` names the exact model files behind the published test numbers.
- The sealed year: `reports/sealed_opened.json` records every time it was read. Scoring other models there needs `scripts/release.py sealed --open-sealed --reproducing`, which writes separate files and is recorded as a reproduction.
