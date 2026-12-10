from __future__ import annotations

import traceback
from dataclasses import dataclass
from uuid import UUID, uuid4

import structlog.contextvars


@dataclass(frozen=True)
class RequestContext:
    request_id: str


def serialize_exception(exc: BaseException, seen: set[int] | None = None) -> dict[str, object]:
    seen = seen or set()
    if id(exc) in seen:
        return {"type": type(exc).__name__, "message": "[Circular cause]", "stack": ""}
    seen.add(id(exc))
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "stack": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        **({"cause": serialize_exception(cause, seen)} if cause is not None else {}),
    }


def _parse_request_id(value: str | None) -> str | None:
    try:
        parsed = UUID((value or "").strip())
    except ValueError:
        return None
    return str(parsed) if parsed.version == 4 else None


def bind_request_context(*, request_id: str | None, require_request_id: bool) -> RequestContext:
    parsed = _parse_request_id(request_id)
    if require_request_id and parsed is None:
        raise ValueError("valid UUID v4 X-Request-ID is required")
    context = RequestContext(request_id=parsed or str(uuid4()))
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=context.request_id)
    return context
