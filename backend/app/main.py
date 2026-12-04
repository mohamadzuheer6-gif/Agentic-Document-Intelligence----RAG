"""FastAPI application entrypoint."""

from app.observability.langsmith_bootstrap import apply_langsmith_env

apply_langsmith_env()

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_error_handlers
from app.api.routers.approvals import router as approvals_router
from app.api.routers.diagnostics import router as diagnostics_router
from app.api.routers.documents import router as documents_router
from app.api.routers.evaluation import router as evaluation_router
from app.api.routers.health import router as health_router
from app.api.routers.chat import router as chat_router
from app.api.routers.query import router as query_router
from app.core.config import get_settings
from app.storage.db.init_db import init_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Application startup/shutdown hooks."""
    await init_database()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI app instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description="Backend API for document ingestion, retrieval, approval, and draft dispatch.",
        version="0.7.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(health_router, prefix="/health", tags=["health"])
    app.include_router(documents_router, prefix="/documents", tags=["documents"])
    app.include_router(approvals_router, prefix="/approvals", tags=["approvals"])
    app.include_router(query_router, prefix="/query", tags=["query"])
    app.include_router(chat_router, prefix="/chat", tags=["chat"])
    app.include_router(diagnostics_router, prefix="/diagnostics", tags=["diagnostics"])
    app.include_router(evaluation_router, prefix="/evaluation", tags=["evaluation"])
    return app


app = create_app()
