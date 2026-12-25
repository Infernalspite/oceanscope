# Demonstration script

About eight minutes. Needs processed data; the model panels need a trained model (the viewer says so where one is missing, and GLORYS and the climatology work without it).

## Start

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --port 8000
```

In a second terminal (needs Node.js):

```powershell
npm --prefix web run dev
```

Or, with Docker (not yet built or tried): `docker compose --env-file .env -f deploy/docker-compose.yml up -d app` and open `http://localhost:8000`.

## Walk-through

| Minute | Show | Say |
|---|---|---|
| 0–1 | Globe, then a guided tour | Satellites see the surface; this estimates what is underneath |
| 1–2 | 3D block: depth slider, isotherm surface, vertical section across the Bay of Bengal | The thermocline and its shape |
| 2–3 | Source switch: AquaDepth, GLORYS, climatology, difference | What is a measurement, what is a model, what is normal |
| 3–4 | Click an Argo float: its profile against the estimate | The check a reader can make |
| 4–5 | Point tab: trust panel (interval, skill, nearest float), "Explain" | Where the estimate can be relied on, and what drove it |
| 5–6 | Events tab: heatwave map, a cyclone replay, next-float map | Unusual conditions, flagged only where the data can support it |
| 6–7 | Ask tab: "How warm is it at 100 m here, and is that unusual?" | The answer lists what it looked up |
| 7–8 | Data tab: NetCDF download, the OPeNDAP and WMS addresses, upload a file | Open interfaces, no client installs |

## Say plainly

This is research support, not a forecast or advisory. Below a few hundred metres the satellite signal is weak and the intervals show it.
