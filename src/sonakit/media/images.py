from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError
from pillow_heif import HeifImage

from sonakit.core.config import get_settings
from sonakit.core.errors import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
)

from .heif import decode_primary, is_heif, open_primary


class ImageFormat(StrEnum):
    JPEG = "JPEG"
    PNG = "PNG"
    WEBP = "WEBP"
    HEIF = "HEIF"

    @property
    def media_type(self) -> str:
        return {
            ImageFormat.JPEG: "image/jpeg",
            ImageFormat.PNG: "image/png",
            ImageFormat.WEBP: "image/webp",
            ImageFormat.HEIF: "image/heif",
        }[self]

    @property
    def extension(self) -> str:
        return {ImageFormat.JPEG: "jpg", ImageFormat.PNG: "png", ImageFormat.WEBP: "webp"}[self]


@dataclass(slots=True)
class DecodedImage:
    image: Image.Image
    source_format: ImageFormat
    had_alpha: bool


_settings = get_settings()


def ensure_upload_size(data: bytes) -> None:
    if len(data) > _settings.max_upload_bytes:
        raise ImageTooLargeError(
            "The uploaded file exceeds the "
            f"{_settings.max_upload_bytes // (1024 * 1024)} MiB limit."
        )


PHOTO_FORMATS = frozenset({ImageFormat.JPEG, ImageFormat.PNG, ImageFormat.WEBP})
AGE_PHOTO_FORMATS = PHOTO_FORMATS | {ImageFormat.HEIF}


def _unsupported(allowed: frozenset[ImageFormat]) -> UnsupportedImageFormatError:
    if ImageFormat.HEIF in allowed:
        return UnsupportedImageFormatError(
            "Upload a static JPEG, PNG, WebP, or supported HEIC/HEIF photo. "
            "Export a Live Photo key still, or export ProRAW/DNG and other formats as JPEG."
        )
    return UnsupportedImageFormatError()


def _validate_dimensions(size: tuple[int, int]) -> None:
    width, height = size
    if width <= 0 or height <= 0:
        raise InvalidImageError("The image dimensions are invalid.")
    if width > _settings.max_image_dimension or height > _settings.max_image_dimension:
        raise ImageTooLargeError(
            f"An image side exceeds {_settings.max_image_dimension}px. Resize the photo."
        )
    pixels = width * height
    if pixels > _settings.max_image_pixels:
        raise ImageTooLargeError(
            f"The photo exceeds {_settings.max_image_pixels:,} pixels. "
            "Resize or export at lower resolution."
        )
    if Image.MAX_IMAGE_PIXELS is not None and pixels > Image.MAX_IMAGE_PIXELS:
        raise ImageTooLargeError("The image dimensions exceed the decoder limit. Resize the photo.")


@contextmanager
def _image_errors(reason: str) -> Iterator[None]:
    try:
        yield
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageTooLargeError(
            "The image dimensions exceed the decoder limit. Resize the photo."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(reason=reason) from exc


@dataclass(slots=True)
class PreparedImage:
    source: Image.Image | HeifImage | None
    source_format: ImageFormat
    size: tuple[int, int]
    encoded_size: int

    @property
    def pixels(self) -> int:
        return self.size[0] * self.size[1]

    @property
    def needs_extra_decode_memory(self) -> bool:
        if isinstance(self.source, HeifImage):
            return self.source.has_alpha or self.source.info["bit_depth"] > 8
        if isinstance(self.source, Image.Image):
            return (
                "A" in self.source.getbands()
                or "transparency" in self.source.info
                or self.source.mode.startswith("I;16")
            )
        return False

    def close(self) -> None:
        if isinstance(self.source, Image.Image):
            self.source.close()
        self.source = None

    def decode(self) -> DecodedImage:
        with _image_errors("image_decode_failed"):
            source = self.source
            if isinstance(source, HeifImage):
                oriented = decode_primary(source)
                _validate_dimensions(oriented.size)
                if oriented.size != self.size:
                    raise InvalidImageError(
                        "Decoded HEIF dimensions do not match its primary item."
                    )
            elif isinstance(source, Image.Image):
                source.load()
                oriented = ImageOps.exif_transpose(source)
            else:
                raise RuntimeError("Image input is closed.")
            had_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
            normalized = _convert_to_srgb(oriented, preserve_alpha=had_alpha)
            normalized.load()
            normalized.info.clear()
            return DecodedImage(normalized, self.source_format, had_alpha)


def prepare_image(data: bytes, *, allowed: frozenset[ImageFormat] = PHOTO_FORMATS) -> PreparedImage:
    """Read container metadata and retain the primary image for one later pixel decode."""
    ensure_upload_size(data)
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    with _image_errors("image_probe_failed"):
        if is_heif(data):
            if ImageFormat.HEIF not in allowed:
                raise _unsupported(allowed)
            primary = open_primary(data)
            _validate_dimensions(primary.size)
            return PreparedImage(primary, ImageFormat.HEIF, primary.size, len(data))
        # Recognize an exported still separately from a Live Photo video or other ISO BMFF media.
        if data[4:8] == b"ftyp" and ImageFormat.HEIF in allowed:
            raise _unsupported(allowed)

        source = Image.open(io.BytesIO(data))
        try:
            if source.format not in allowed:
                raise _unsupported(allowed)
            _validate_dimensions(source.size)
            if getattr(source, "n_frames", 1) != 1:
                raise InvalidImageError("Upload one static photo. Export a single still frame.")
            return PreparedImage(source, ImageFormat(source.format), source.size, len(data))
        except BaseException:
            source.close()
            raise


def decode_image(
    data: bytes | PreparedImage, *, allowed: frozenset[ImageFormat] = PHOTO_FORMATS
) -> DecodedImage:
    prepared = prepare_image(data, allowed=allowed) if isinstance(data, bytes) else data
    try:
        return prepared.decode()
    finally:
        prepared.close()


def _convert_to_srgb(image: Image.Image, *, preserve_alpha: bool) -> Image.Image:
    icc_profile = image.info.get("icc_profile")
    if not icc_profile:
        return image if not preserve_alpha or image.mode == "RGBA" else image.convert("RGBA")

    alpha = image.convert("RGBA").getchannel("A") if preserve_alpha else None
    try:
        input_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        output_profile = ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(
            image.convert("RGB"),
            input_profile,
            output_profile,
            outputMode="RGB",
        )
        if alpha is not None:
            converted.putalpha(alpha)
        return converted
    except (ImageCms.PyCMSError, OSError, ValueError) as exc:
        raise InvalidImageError("The image contains an invalid ICC color profile.") from exc


def flatten_alpha(image: Image.Image, background_color: str) -> Image.Image:
    if "transparency" not in image.info and not any(
        band in {"A", "a"} for band in image.getbands()
    ):
        return image if image.mode == "RGB" else image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, background_color)
    background.alpha_composite(rgba)
    return background.convert("RGB")


def encode_image(
    image: Image.Image,
    output_format: ImageFormat,
    *,
    quality: int = 90,
    optimize: bool = True,
    progressive: bool = False,
    background_color: str = "#FFFFFF",
) -> bytes:
    output = io.BytesIO()
    save_options: dict[str, object] = {}
    prepared = image

    if output_format == ImageFormat.JPEG:
        prepared = flatten_alpha(image, background_color)
        save_options.update(quality=quality, optimize=optimize, progressive=progressive)
    elif output_format == ImageFormat.PNG:
        prepared = image.convert("RGBA") if image.mode in {"RGBA", "LA"} else image.convert("RGB")
        save_options.update(optimize=optimize)
    elif output_format == ImageFormat.WEBP:
        prepared = image.convert("RGBA") if image.mode in {"RGBA", "LA"} else image.convert("RGB")
        save_options.update(quality=quality, method=6)

    prepared.save(output, format=output_format.value, **save_options)
    return output.getvalue()
