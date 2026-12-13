"""FastAPI application factory serving REST API and bundled React frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import AppContext, build_router
from app.config import get_resource_dir
from app.storage.database import StudioDatabase


def create_app(db_path: Path | None = None) -> FastAPI:
    ctx = AppContext(db=StudioDatabase(db_path=db_path))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        def _warm() -> None:
            try:
                import torch  # noqa: F401
            except Exception:
                pass
        threading.Thread(target=_warm, daemon=True).start()
        yield
        ctx.runtime.unload_all()

    app = FastAPI(
        title="Local AI Semantic Search Studio",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    # Localhost-only CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8420",
            "http://localhost:8420",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(build_router(ctx))

    # Serve compiled React UI in production / portable builds
    frontend_dist = get_resource_dir() / "frontend" / "dist"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="ui-assets")

        @app.get("/", include_in_schema=False)
        def serve_root() -> FileResponse:
            return FileResponse(str(frontend_dist / "index.html"))

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = (frontend_dist / full_path).resolve()
            if candidate.is_file() and frontend_dist.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(frontend_dist / "index.html"))

    return app


app = create_app()
