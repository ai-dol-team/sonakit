from collections.abc import Sequence

from .errors import CapabilityError, ImageTooLargeError

MULTIPART_OVERHEAD_BYTES = 64 * 1024
IMAGE_SOURCE_JSON_OVERHEAD_BYTES = 4096


def base64_data_limit(maximum: int) -> int:
    return 4 * ((maximum + 2) // 3)


def declared_body_length(values: Sequence[str], limit: int) -> int | None:
    if not values:
        return None
    if len(values) != 1 or not values[0].isascii() or not values[0].isdecimal():
        raise CapabilityError("invalid_upload", "Invalid Content-Length.", 400)
    # Compare decimal strings before converting arbitrarily long header values.
    value = values[0].lstrip("0") or "0"
    maximum = str(limit)
    if len(value) > len(maximum) or (len(value) == len(maximum) and value > maximum):
        raise ImageTooLargeError("The request exceeds the body size limit.")
    return int(value)
