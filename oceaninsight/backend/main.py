"""OceanInsight — FastAPI application.

Run with:  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import state
from backend.config import get_settings
from backend.database import init_db
from backend.routers import analysis, analytics, discovery, reports, samples, system
from backend.services.storage import ensure_dirs

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("oceaninsight")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_dirs()
    init_db()
    from backend.database import SessionLocal
    from backend.services.analysis_service import recover_interrupted
    with SessionLocal() as db:
        recover_interrupted(db)
    state.model_manager.load()
    from backend.services.seed import ensure_organisms
    with SessionLocal() as db:
        ensure_organisms(db)      # reference rows for the classes of a registered model
        db.commit()
    log.info("%s v%s ready — %s", settings.app_name, settings.app_version, state.model_manager.banner)
    yield


app = FastAPI(
    title="OceanInsight API",
    version=settings.app_version,
    description="AI-powered marine microorganism analysis platform — detection, identification, counting, "
                "unknown-organism tracking, historical similarity, analytics and research reports.",
    lifespan=lifespan,
    docs_url="/api/docs", redoc_url="/api/redoc", openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list, allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def http_error(_request: Request, exc: StarletteHTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "http_error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": {"code": "validation_error", "message": "Invalid request.",
                                                            "details": exc.errors()}})


@app.exception_handler(Exception)
async def unhandled_error(_request: Request, exc: Exception):
    """Details go to the log. In production the client only gets a generic,
    actionable message; in development the exception type helps debugging."""
    log.exception("Unhandled error")
    if settings.environment.lower().startswith("prod"):
        message = "The request could not be completed. The error has been logged."
    else:
        message = f"{type(exc).__name__}: {exc}"
    return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": message}})


for r in (system.router, analysis.router, samples.router, analytics.router, discovery.router, reports.router):
    app.include_router(r)

# --- static assets & pages -------------------------------------------------------
class FreshStaticFiles(StaticFiles):
    """Interface files that a browser must check before it reuses them.

    Without a ``Cache-Control`` header a browser guesses how long a file stays
    valid and can go on using last month's script beside this month's page.
    ``no-cache`` makes it ask first; an unchanged file costs one short 304.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response


frontend = settings.frontend_path
ensure_dirs()
app.mount("/static", FreshStaticFiles(directory=str(frontend)), name="static")
app.mount("/uploads", StaticFiles(directory=str(settings.upload_path)), name="uploads")


@app.get("/", include_in_schema=False)
def landing():
    return FileResponse(str(frontend / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/app", include_in_schema=False)
def dashboard():
    return FileResponse(str(frontend / "app.html"), headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(str(frontend / "assets" / "img" / "favicon.svg"), media_type="image/svg+xml")
