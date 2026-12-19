# Deploying Data Analysis Studio on Render (free plan)

This folder is the deployment build. It runs the FastAPI backend and serves the built
React frontend from the same service, so one Render web service is enough.

## What was added for deployment (nothing else in the app changed)

| File | Purpose |
|---|---|
| `requirements.txt` (root) | Runtime pins only: the packages `backend/*.py` actually import. The verification-only `httpx` and `pypdf` were dropped. |
| `render.yaml` | Blueprint: one free Python web service, build `pip install -r requirements.txt`, start `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, health check `/api/health`, `PYTHON_VERSION=3.10.12`, `DAS_DB_PATH=/tmp/data_analysis_studio.db`. |
| `.python-version` | `3.10.12`, the version the pinned wheels were verified on. Without it Render builds on 3.14 and the pins fail. |
| `frontend/dist/` | Prebuilt frontend, committed so the Render build needs no Node.js. |
| `frontend/public/manifest.webmanifest`, `frontend/public/sw.js`, `frontend/public/icons/` | PWA install: manifest, maskable icons, service worker (network-first, never caches `/api`). |
| `backend/main.py` (last 9 lines) | Mounts `frontend/dist` with `StaticFiles` when the folder exists. No API route or behaviour changed. |
| `frontend/src/App.jsx` | Off-canvas sidebar below `md` with a top bar and overlay; fixed 256px column from `md` up, as before. Statistics untouched. |

`/api/health` already existed (`{"status":"ok","version":"2.2.0",...}`), so no health endpoint was added.

## Run it locally the way Render does

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PORT=8000 uvicorn backend.main:app --host 0.0.0.0 --port $PORT
# open http://127.0.0.1:8000
```

Rebuild the frontend only if you change `frontend/src`:

```bash
cd frontend && npm ci && npm run build     # writes frontend/dist
```

## Render setup used

- Blueprint (`render.yaml`) at the repository root, branch `main`.
- Service type web, runtime Python, plan free, region Frankfurt.
- Deploy takes about 3 minutes; the first request after 15 idle minutes takes about a minute.

## Free-plan behaviour you must plan for

- The instance sleeps after 15 minutes without traffic.
- The filesystem is ephemeral: the SQLite file at `DAS_DB_PATH` is wiped on sleep,
  restart and redeploy, so saved projects do not survive. Export the cleaned CSV and
  the PDF/DOCX report before leaving the app.
- The URL is public with no authentication.

## Tested

- Clean venv install from `requirements.txt`, then the exact start command with `PORT` set:
  front page, `/api/health`, manifest, service worker, icons, sample CSV import (124 rows),
  Welch t-test (mean difference 11.6793, p = 3.24e-05), 230 KB PDF report.
- Memory: 220 MB RSS idle, 247 MB after import + t-test + PDF (free plan gives 512 MB).
- Same checks repeated against the deployed URL.
- Mobile layout at 390x844: no horizontal overflow, drawer opens and closes.

## Not tested

- Install on a physical iPhone or Android device.
- A real sleep/wake cycle on the free plan.
- Large uploads near the 50 MB limit under the 512 MB memory cap.
