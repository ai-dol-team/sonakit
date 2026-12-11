from typing import Any

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse


class CapabilityError(HTTPException):
    """An HTTP error preserved through FastAPI's built-in body parsers."""

    def __init__(
        self,
        code: str,
        detail: str,
        status_code: int = 400,
        reason: str | None = None,
        retry_after: int | None = None,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        self.code = code
        self.reason = reason
        self.retry_after = retry_after
        self.diagnostics = diagnostics

    def __str__(self) -> str:
        return self.detail


def capability_error_response(exc: CapabilityError, request_id: str | None) -> JSONResponse:
    content = {"code": exc.code, "detail": exc.detail, "request_id": request_id}
    if exc.reason is not None:
        content["reason"] = exc.reason
    if exc.diagnostics is not None:
        content["diagnostics"] = exc.diagnostics
    return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)


class InvalidImageError(CapabilityError):
    def __init__(
        self,
        detail: str = "The uploaded image is invalid or corrupted.",
        *,
        reason: str | None = None,
    ) -> None:
        super().__init__("invalid_image", detail, 400, reason=reason)


class ImageTooLargeError(CapabilityError):
    def __init__(self, detail: str) -> None:
        super().__init__("image_too_large", detail, 413)


class UnsupportedImageFormatError(CapabilityError):
    def __init__(self, detail: str = "Only JPEG, PNG, and WebP images are supported.") -> None:
        super().__init__("unsupported_image_format", detail, 415)
