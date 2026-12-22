# Deploy OceanInsight to Vercel (project-review demo)

1. Connect your GitHub repository to Vercel and import `OceanInsight-Platform`.
2. Set **Root Directory** to `oceaninsight` (not the older root-level scaffold).
3. Use the **FastAPI** framework preset and default install/build settings. The `app.py` entrypoint imports the existing FastAPI app; no separate frontend build is required.
4. Deploy, and test `/`, `/app`, `/api/system/health` and `/api/system/status`. Confirm `model_mode` is `ACTIVE`, then upload one of the public example micrographs under `docs/examples/phyto` from the repository.

## Limits and intended use

This is a **temporary project demonstration**, not a production research-data platform. The trained ONNX model stays bundled with the application. SQLite, sample images, generated reports and settings live in `/tmp`, are instance-local and may disappear on restart or scaling. Visitors can access shared demo records without authentication; do not upload private or confidential material. The upload limit is 4 MB to fit the Vercel Function request body limit. Analysis completes in the upload request instead of relying on a background task. Later API requests and image requests can land on other instances, so history and results are not guaranteed to persist. The app may also encounter function size, cold-start, execution or account-plan limits.

For durable use, add an authenticated application, shared hosted database, object storage for images and reports, and reliable job processing (or host the entire app on a stateful Python service). The existing local commands (`setup.bat`, `run.bat`, or Uvicorn with `backend.main:app`) are unchanged.
