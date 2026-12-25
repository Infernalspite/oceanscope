# Setup

Built and checked on Windows 11 with Python 3.12, Docker Desktop and an NVIDIA GPU (driver 610, CUDA 13.0 build of PyTorch). Commands are PowerShell, run from the repository root.

## 1. Python environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

PyTorch stays at 2.14.1 because PyTorch Geometric 2.8.1 does not import on 2.16. To change a dependency, edit `requirements.txt`, install it, then refresh the lock file.

## 2. Local settings

Copy `.env.example` to `.env` and set a database password. `.env` is never committed.

## 3. Services

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml up -d db
docker compose --env-file .env -f deploy/docker-compose.yml --profile tools build processing
```

The database listens on `127.0.0.1:5433` only. CDO and xESMF run in the `processing` container.

## 4. Data provider accounts

Create free accounts at [Copernicus Marine](https://data.marine.copernicus.eu/register) and [NASA Earthdata](https://urs.earthdata.nasa.gov/users/new), then sign in. Credentials are stored in your home folder.

```powershell
.\.venv\Scripts\python.exe scripts\login.py copernicus
```

```powershell
.\.venv\Scripts\python.exe scripts\login.py earthdata
```

NASA ocean colour files may also need the "OB.DAAC Data Access" application approved in your Earthdata profile.

## 5. Checks

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

```powershell
.\.venv\Scripts\python.exe -I scripts\fetch_samples.py
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 6. Experiment tracking

MLflow stores runs in `mlflow.db`; DVC versions the data. Telemetry and analytics are turned off.

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

## 7. Viewer

The web viewer needs Node.js LTS (`winget install OpenJS.NodeJS.LTS`).

```powershell
npm --prefix web install
```

```powershell
npm --prefix web run dev
```

It opens on `http://localhost:5173` and talks to the service on port 8000.

## 8. The ocean assistant

Optional. Put an API key from <https://console.anthropic.com> in `.env` as `ANTHROPIC_API_KEY`. Each question costs a little. `OCEANSCOPE_ASSISTANT_MODEL` chooses another model.
