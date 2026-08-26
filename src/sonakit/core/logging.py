import logging
import re
import sys

import structlog

from sonakit.core.config import get_settings


def _ensure_log_contract(
    _logger: logging.Logger, _method_name: str, event_dict: dict[str, object]
) -> dict[str, object]:
    event_dict["service_name"] = get_settings().service_name
    raw_event = str(event_dict.get("event") or "log")
    if "message" not in event_dict:
        event_dict["message"] = raw_event
        match = re.search(r"(?:^|\s)event=([a-zA-Z0-9._-]+)", raw_event)
        event_dict["event"] = (
            match.group(1) if match else raw_event.split(" ", 1)[0].replace("_", ".")
        )
    return event_dict


def configure_logging() -> None:
    settings = get_settings()
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        _ensure_log_contract,
    ]
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
        foreign_pre_chain=shared_processors,
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
