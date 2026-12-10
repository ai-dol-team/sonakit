from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

import cv2
import structlog
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from sonakit.api.router import MEDIA_POST_PATHS, api_router
from sonakit.capabilities import CAPABILITY_MODULES
from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError, capability_error_response
from sonakit.core.logging import configure_logging
from sonakit.core.observability import bind_request_context, serialize_exception
from sonakit.core.resource_middleware import ResourceMiddleware
from sonakit.core.resources import get_scheduler

settings = get_settings()
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    cv2.setNumThreads(1)
    for capability in CAPABILITY_MODULES:
        if capability.validate_runtime is not None:
            capability.validate_runtime()
        logger.info("capability.ready", message="Capability is ready", capability=capability.name)
    get_scheduler()
    yield


configure_logging()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "API-first reusable media capabilities. Each capability exposes an independent HTTP "
        "contract while sharing security and observability infrastructure."
    ),
    openapi_tags=[
        {"name": "Platform", "description": "Health and capability discovery."},
        {
            "name": "Image Watermark",
            "description": "Render request-specific multilingual text onto an image.",
        },
        {
            "name": "Image Compression",
            "description": "Reduce encoded image size while preserving format and dimensions.",
        },
        {
            "name": "Image Conversion",
            "description": "Convert JPEG, PNG, and WebP images between supported formats.",
        },
        {
            "name": "Image Nudity",
            "description": "Detect body regions and black out selected categories locally.",
        },
        {
            "name": "Image Minor Detection",
            "description": (
                "Screen eligible detected people using local age models "
                "and a configured age threshold."
            ),
        },
        {
            "name": "QR Code",
            "description": "Generate PNG QR codes and recognize QR codes in images.",
        },
        {
            "name": "Video Thumbnail",
            "description": "Extract a JPEG cover frame from a remote HTTP(S) video.",
        },
    ],
    swagger_ui_parameters={"displayRequestDuration": True, "tryItOutEnabled": True},
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "Content-Disposition",
            "X-Image-Width",
            "X-Image-Height",
            "X-Censored-Count",
            "X-Watermark-Font-Size",
            "X-Watermark-Layout",
            "X-Watermark-Count",
            "X-Watermark-Position",
            "X-Source-Bytes",
            "X-Output-Bytes",
            "X-Compression-Ratio",
            "X-Frame-Time-Seconds",
            "X-Frame-Strategy",
            "X-Source-Duration-Seconds",
        ],
    )


app.add_middleware(ResourceMiddleware, paths=MEDIA_POST_PATHS)


@app.middleware("http")
async def request_context(request: Request, call_next):
    requires_request_id = request.url.path.startswith("/api/v1/") and request.url.path not in {
        "/api/v1/health",
        "/api/v1/capabilities",
    }
    try:
        context = bind_request_context(
            request_id=request.headers.get("x-request-id"),
            require_request_id=requires_request_id,
        )
    except ValueError as exc:
        context = bind_request_context(request_id=None, require_request_id=False)
        return JSONResponse(
            status_code=400,
            content={
                "code": "invalid_request_id",
                "detail": str(exc),
                "request_id": context.request_id,
            },
            headers={"X-Request-ID": context.request_id},
        )
    request.state.request_id = context.request_id
    started_at = perf_counter()
    logger.info(
        "http.server.started",
        message="HTTP request started",
        method=request.method,
        path=request.url.path,
    )
    response = await call_next(request)
    logger.info(
        "http.server.completed",
        message="HTTP request completed",
        method=request.method,
        path=request.url.path,
        http_status_code=response.status_code,
        duration_ms=round((perf_counter() - started_at) * 1000),
    )
    response.headers["X-Request-ID"] = request.state.request_id
    return response


@app.exception_handler(CapabilityError)
async def capability_error_handler(request: Request, exc: CapabilityError) -> JSONResponse:
    logger.warning(
        "capability.failed",
        message="Capability request failed",
        reason=exc.reason,
        **(
            {"error": serialize_exception(exc)}
            if exc.status_code >= 500 and exc.reason is None
            else {}
        ),
        code=exc.code,
        http_status_code=exc.status_code,
        path=request.url.path,
    )
    return capability_error_response(exc, request.state.request_id)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "code": "validation_error",
            "detail": jsonable_encoder(exc.errors()),
            "request_id": request.state.request_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": "http_error",
            "detail": exc.detail,
            "request_id": request.state.request_id,
        },
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "request.failed",
        message="Unhandled request failure",
        error=serialize_exception(exc),
        code="internal_error",
        path=request.url.path,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "code": "internal_error",
            "detail": "An unexpected internal error occurred.",
            "request_id": request.state.request_id,
        },
    )


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": settings.app_name, "version": settings.app_version, "docs": "/docs"}


app.include_router(api_router)
