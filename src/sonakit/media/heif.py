"""Decode one HEIF primary item without registering a global Pillow format."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from struct import unpack_from

import numpy as np
import pillow_heif
from PIL import Image
from pillow_heif import HeifImage

from sonakit.core.errors import (
    CapabilityError,
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
)

pillow_heif.options.DECODE_THREADS = 1
pillow_heif.options.THUMBNAILS = False
pillow_heif.options.DEPTH_IMAGES = False
pillow_heif.options.AUX_IMAGES = False
pillow_heif.options.DISABLE_SECURITY_LIMITS = False

_STILL_BRANDS = {b"mif1", b"heic", b"heix", b"heim", b"heis", b"heif"}
_SEQUENCE_BRANDS = {b"msf1", b"hevc", b"hevx", b"hevm", b"hevs"}
_OTHER_BRANDS = {b"avif", b"avis"}
_MAX_BRAND_BOX = 64 * 1024
_TO_SRGB = {
    9: np.array(
        [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
        dtype=np.float32,
    ),
    12: np.array(
        [[1.2249, -0.2249, 0], [-0.0421, 1.0421, 0], [-0.0196, -0.0786, 1.0983]],
        dtype=np.float32,
    ),
}


def _single_photo_error() -> InvalidImageError:
    return InvalidImageError(
        "Upload one static photo. Export a single still or Live Photo key photo."
    )


def is_heif(data: bytes) -> bool:
    if data[4:8] != b"ftyp" or len(data) < 12:
        return False
    size = int.from_bytes(data[:4], "big")
    major_offset = 16 if size == 1 else 8
    if size == 1:
        size = int.from_bytes(data[8:16], "big")
    major = data[major_offset : major_offset + 4]
    if major in _OTHER_BRANDS:
        return False
    accepted = _STILL_BRANDS | _SEQUENCE_BRANDS
    return major in accepted or any(
        data[i : i + 4] in accepted
        for i in range(major_offset + 8, min(size, len(data), _MAX_BRAND_BOX) - 3, 4)
    )


def _validate_container(data: bytes) -> None:
    # libheif reads still items. Reject movie/sequence tracks even if a still item is present.
    offset = 0
    for _ in range(1024):
        if offset == len(data):
            return
        if len(data) - offset < 8:
            break
        size, kind = unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            if len(data) - offset < 16:
                break
            size = unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = len(data) - offset
        if size < header or size > len(data) - offset:
            break
        if kind == b"ftyp":
            payload = offset + header
            if size > _MAX_BRAND_BOX:
                raise ImageTooLargeError("The HEIF file type box exceeds decoder limits.")
            if size < header + 8 or (size - header) % 4:
                break
            brands = {data[payload : payload + 4]}
            brands.update(data[i : i + 4] for i in range(payload + 8, offset + size, 4))
            if brands & _SEQUENCE_BRANDS:
                raise _single_photo_error()
            if brands & _OTHER_BRANDS:
                raise UnsupportedImageFormatError("Export this image as a standard JPEG.")
        if kind == b"moov":
            raise _single_photo_error()
        offset += size
    raise InvalidImageError("The HEIF container is damaged or exceeds its structure limits.")


@contextmanager
def heif_errors() -> Iterator[None]:
    try:
        yield
    except MemoryError as exc:
        raise CapabilityError(
            "age_busy", "Insufficient memory for image decoding. Retry later.", 503
        ) from exc
    except ValueError as exc:
        # The pinned binding maps libheif security-limit failures to ValueError.
        if "security limit" in str(exc).lower():
            raise ImageTooLargeError(
                "The HEIF container exceeds decoder limits. Resize or export a JPEG."
            ) from exc
        raise InvalidImageError("The HEIF photo is damaged. Export a new copy.") from exc
    except (NotImplementedError, SyntaxError) as exc:
        raise UnsupportedImageFormatError(
            "This HEIF encoding is unsupported. Export a standard JPEG."
        ) from exc
    except (EOFError, OSError, RuntimeError) as exc:
        raise InvalidImageError("The HEIF photo is damaged. Export a new copy.") from exc


def open_primary(data: bytes) -> HeifImage:
    _validate_container(data)
    with heif_errors():
        photo = pillow_heif.open_heif(data, convert_hdr_to_8bit=False)
    if len(photo) > 1:
        raise _single_photo_error()
    if len(photo) == 0 or not photo[0].info["primary"]:
        raise InvalidImageError("The HEIF container has no primary photo. Export a new copy.")
    return photo[0]


def _linearize(rgb: np.ndarray, transfer: int) -> np.ndarray:
    if transfer in {2, 13}:
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if transfer in {1, 6, 14, 15}:
        return np.where(rgb < 0.081, rgb / 4.5, ((rgb + 0.099) / 1.099) ** (1 / 0.45))
    if transfer in {4, 5}:
        return rgb ** (2.2 if transfer == 4 else 2.8)
    if transfer == 8:
        return rgb
    if transfer == 16:
        # ST 2084 EOTF with SDR reference white at 203 cd/m².
        power = rgb ** (32 / 2523)
        return (np.maximum(power - 3424 / 4096, 0) / (2413 / 128 - (2392 / 128) * power)) ** (
            16384 / 2610
        ) * (10000 / 203)
    if transfer == 18:
        # BT.2100 HLG reference display. Apply the system gamma below using luminance.
        return np.where(
            rgb <= 0.5, rgb**2 / 3, (np.exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12
        )
    raise UnsupportedImageFormatError(
        "This HEIF transfer curve is unsupported. Export an SDR JPEG."
    )


def _to_srgb(rgb: np.ndarray, primaries: int, transfer: int) -> np.ndarray:
    linear = _linearize(rgb, transfer)
    if primaries in _TO_SRGB:
        linear = linear @ _TO_SRGB[primaries].T
    elif primaries not in {1, 2}:
        raise UnsupportedImageFormatError(
            "This HEIF color gamut is unsupported. Export an SDR JPEG."
        )
    if transfer in {16, 18}:
        luminance = np.maximum(linear @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0)
        if transfer == 18:
            gain = luminance**0.2 * (1000 / 203)
            luminance *= gain
            linear *= gain[..., None]
        # Compress highlights above a 75% SDR knee without cutting them off at white.
        shoulder = np.maximum(luminance - 0.75, 0)
        mapped = np.minimum(luminance, 0.75) + shoulder / (1 + 4 * shoulder)
        linear *= (mapped / np.maximum(luminance, 1e-8))[..., None]
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def decode_primary(primary: HeifImage) -> Image.Image:
    """libheif applies item rotations and mirrors. EXIF is descriptive for HEIF."""
    profile = primary.info.get("nclx_profile", {})
    primaries = profile.get("color_primaries", 2)
    transfer = profile.get("transfer_characteristics", 2)
    icc = primary.info.get("icc_profile")
    if (
        primary.mode in {"RGB", "RGBA"}
        and not primary.premultiplied_alpha
        and (icc or (primaries in {1, 2} and transfer in {2, 13}))
    ):
        with heif_errors():
            image = primary.to_pillow()
        image.info.clear()
        if icc:
            image.info["icc_profile"] = icc
        return image
    with heif_errors():
        pixels = np.asarray(primary)[:, : primary.size[0]]
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    has_alpha = primary.has_alpha
    max_value = np.iinfo(pixels.dtype).max
    output = np.empty((*pixels.shape[:2], 4 if has_alpha else 3), np.uint8)
    for top in range(0, pixels.shape[0], 128):
        block = pixels[top : top + 128].astype(np.float32) / max_value
        alpha = block[..., -1:] if has_alpha else None
        rgb = block[..., :1] if block.shape[2] <= 2 else block[..., :3]
        if primary.premultiplied_alpha and alpha is not None:
            rgb = np.minimum(rgb / np.maximum(alpha, 1e-8), 1)
        if not icc or transfer in {16, 18}:
            rgb = _to_srgb(np.broadcast_to(rgb, (*rgb.shape[:2], 3)), primaries, transfer)
        output[top : top + len(block), :, :3] = np.rint(rgb * 255).astype(np.uint8)
        if alpha is not None:
            output[top : top + len(block), :, 3:] = np.rint(alpha * 255).astype(np.uint8)
    result = Image.fromarray(output)
    if icc and transfer not in {16, 18}:
        result.info["icc_profile"] = icc
    return result
