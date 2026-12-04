# Deploy runbook (M10, D29)

Nothing here has been run against a cloud provider: creating accounts and resources is the
owner's step (D21). Everything below is the exact path from "image builds locally" to a public URL.

## What gets deployed

```
ml.scoring.batch (offline, full ML stack, your laptop)
   └─ writes data/predictions/  (16 parquet tables + metadata.json + clv_lgbm.txt, ~4.5 MB)
        └─ baked into the API image (Dockerfile)  ──►  FastAPI on :8000  /api/v1/*
                                                          ▲
React dashboard (Lovable hosting) ── fetch ───────────────┘  only when VITE_USE_REAL_API=true
```

- One container: `retail-intel-api` (FastAPI + pandas + pyarrow + lightgbm; no scikit-learn, no MLflow).
- Predictions are part of the image, so an image tag is an immutable "prediction snapshot".
  Refresh = rerun the batch job, rebuild, redeploy.
- **Constraint that shapes the choice:** `data/predictions/` is gitignored. A host that builds
  from the GitHub repo will not find it and the build fails at `COPY data/predictions/`. Use a
  host that uploads the local folder, or push a prebuilt image to a registry.

## Local (works today)

```bash
uv run python -m ml.scoring.batch                  # refresh predictions (~7 s)
docker build -t retail-intel-api .                 # or: API_PORT=8002 docker compose up --build
docker run -p 8002:8000 retail-intel-api           # -> http://localhost:8002/docs
curl localhost:8002/api/v1/health
```

Dashboard against it: `VITE_USE_REAL_API=true VITE_API_BASE_URL=http://localhost:8002/api/v1 node_modules/.bin/vite dev --port 8080`
(the API's `CORS_ORIGINS` must include the dashboard origin; the default covers localhost:3000/5173/8080).

## Hosting options (verify current pricing before choosing)

| Host | Cost / card | Idle behaviour | How `data/predictions` gets in |
|---|---|---|---|
| **Hugging Face Spaces (Docker)**, recommended | free tier, no card | sleeps after ~48 h without traffic; first request wakes it (slow) | upload the folder (CLI), not GitHub |
| Fly.io | card required, a few $/month | machines auto-stop/start in ~seconds | `fly deploy` uploads the local folder |
| Render | free tier | spins down after ~15 min; ~1 min cold start | prebuilt image from a registry |
| Railway | trial credit, then paid | always on | prebuilt image or CLI upload |

Why HF Spaces: free without a card, ML recruiters browse it, enough RAM (the API uses ~0.3 GB),
and uploading from the local folder sidesteps the gitignore constraint.
Not needed now: Postgres/Supabase. The data is read-only, a few MB, and loaded into memory at
startup; a database adds a network hop, a secret and a second service. Revisit when something
writes data (e.g. M11 label feedback).

## Runbook A: Hugging Face Spaces (recommended)

1. Owner: create a Space (SDK **Docker**, blank template), e.g. `<user>/retail-intel-api`.
2. Owner: `! uv run --with huggingface_hub huggingface-cli login` (token with write scope; never paste it into chat).
3. Spaces route traffic to port 7860 unless the Space README says otherwise. Upload a `README.md` whose
   front matter contains:
   ```yaml
   ---
   title: Retail Intelligence API
   sdk: docker
   app_port: 8000
   ---
   ```
4. Upload exactly what the Dockerfile needs (binary parquet files go through the Hub API, no git LFS setup):
   ```bash
   uv run --with huggingface_hub huggingface-cli upload <user>/retail-intel-api . . --repo-type space \
     --include "Dockerfile" "README.md" "backend/**" "data/predictions/**"
   ```
5. In the Space settings, add the variable `CORS_ORIGINS=https://<your-lovable-domain>`.
6. Check: `https://<user>-retail-intel-api.hf.space/api/v1/health` and `/api/v1/ops/metrics` after a few calls.

## Runbook B: Fly.io

```bash
fly launch --no-deploy            # pick a name/region; set internal_port = 8000 in fly.toml
fly secrets set CORS_ORIGINS=https://<your-lovable-domain>
fly deploy                        # builds from the LOCAL folder (respects .dockerignore, which allows data/predictions)
```
In `fly.toml`, `auto_stop_machines = "stop"` + `min_machines_running = 0` keeps cost near zero.

## Runbook C: any registry-based host (Render, Railway)

```bash
docker build -t ghcr.io/<user>/retail-intel-api:<date> .
docker login ghcr.io              # owner: GitHub token with write:packages
docker push ghcr.io/<user>/retail-intel-api:<date>
```
Then "deploy an existing image" in the host UI, port 8000, env `CORS_ORIGINS`.

## Pointing the Lovable dashboard at the API

- Build-time variables: `VITE_USE_REAL_API=true`, `VITE_API_BASE_URL=https://<api-host>/api/v1`.
  Open question: whether Lovable lets you set build-time variables. If not, change the defaults in
  `src/lib/api.ts` / `src/lib/api-http.ts` instead.
- The frontend change reaches Lovable only through `main` (a push is the owner's call).
- The API must list the Lovable origin in `CORS_ORIGINS`, and must be HTTPS (browsers block
  HTTPS pages from calling HTTP APIs: mixed content). Every host above provides HTTPS.

## After any deploy

- `/api/v1/health` returns `asOf: 2011-12-10`.
- `/api/v1/ops/metrics` p95 per route stays in the tens of ms (local baseline in D29).
- Open the dashboard: KPI cards show £9.8M-scale numbers (real data), not mock figures.
