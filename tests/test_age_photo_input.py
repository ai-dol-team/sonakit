from io import BytesIO
from time import monotonic

import numpy as np
import pillow_heif
import pytest
from PIL import Image, ImageCms, ImageDraw

from sonakit.capabilities.image_minor_detection import provider, service
from sonakit.capabilities.image_minor_detection.models import MinorDetectionReason
from sonakit.capabilities.image_minor_detection.provider import (
    FaceScan,
    LocalAgeProvider,
    detection_tiles,
)
from sonakit.core.errors import (
    CapabilityError,
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
)
from sonakit.media.images import AGE_PHOTO_FORMATS, decode_image, flatten_alpha, prepare_image


def heif_bytes(image, **kwargs):
    output = BytesIO()
    pillow_heif.encode(image.mode, image.size, image.tobytes(), output, quality=95, **kwargs)
    return output.getvalue()


@pytest.mark.parametrize(
    ("orientation", "expected_size", "sample"),
    [(2, (80, 48), (70, 8)), (6, (48, 80), (40, 8)), (7, (48, 80), (40, 70))],
)
def test_heif_item_orientation_applies_once(orientation, expected_size, sample):
    raster = Image.new("RGB", (80, 48), "blue")
    ImageDraw.Draw(raster).rectangle((0, 0, 25, 20), fill="red")
    exif = Image.Exif()
    exif[274] = orientation
    data = heif_bytes(raster, exif=exif.tobytes())
    prepared = prepare_image(data, allowed=AGE_PHOTO_FORMATS)
    assert prepared.size == expected_size
    decoded = decode_image(prepared)
    assert decoded.image.size == expected_size
    r, _, b = decoded.image.getpixel(sample)
    assert r > 220 and b < 30


def test_heif_alpha_and_icc_are_normalized():
    image = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((32, 0, 63, 63), fill=(0, 0, 255, 255))
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    data = heif_bytes(image, icc_profile=srgb)
    decoded = decode_image(data, allowed=AGE_PHOTO_FORMATS)
    assert decoded.had_alpha
    rgb = flatten_alpha(decoded.image, "#FFFFFF")
    assert min(rgb.getpixel((8, 8))) > 245
    assert rgb.getpixel((56, 8))[2] > 235
    with pytest.raises(UnsupportedImageFormatError, match="Only JPEG, PNG, and WebP"):
        decode_image(data)


@pytest.mark.parametrize("transfer", [16, 18])
def test_high_bit_depth_and_hdr_mapping_are_distinct(transfer):
    values = np.broadcast_to(
        np.array([0.1, 0.4, 0.55, 0.75, 0.9, 1.0], dtype=np.float32).repeat(16)[None, :, None],
        (64, 96, 3),
    )
    encoded = np.rint(values * 65535).astype("<u2").tobytes()
    output = BytesIO()
    pillow_heif.encode(
        "RGB;16",
        (96, 64),
        encoded,
        output,
        quality=95,
        bit_depth=10,
        color_primaries=9,
        transfer_characteristics=transfer,
        matrix_coefficients=9,
    )
    data = output.getvalue()
    raw = pillow_heif.open_heif(data, convert_hdr_to_8bit=False)
    assert raw[0].info["bit_depth"] == 10
    assert raw[0].info["nclx_profile"]["transfer_characteristics"] == transfer
    mapped = decode_image(data, allowed=AGE_PHOTO_FORMATS).image
    quantized = pillow_heif.open_heif(data).to_pillow()
    levels = [mapped.getpixel((x, 32))[0] for x in (8, 24, 40, 56, 72, 88)]
    assert levels == sorted(levels)
    assert len(set(levels)) >= 5
    assert abs(levels[2] - quantized.getpixel((40, 32))[0]) > 10


def test_heif_rejects_sequence_multiple_photos_and_oversize(monkeypatch):
    image = Image.new("RGB", (64, 64))
    still = heif_bytes(image)
    for sequence in (still[:8] + b"msf1" + still[12:], still + b"\0\0\0\x08moov"):
        with pytest.raises(InvalidImageError, match="one static photo"):
            prepare_image(sequence, allowed=AGE_PHOTO_FORMATS)
    output = BytesIO()
    collection = pillow_heif.from_pillow(image)
    collection.add_from_pillow(image)
    collection.save(output)
    with pytest.raises(InvalidImageError, match="one static photo"):
        prepare_image(output.getvalue(), allowed=AGE_PHOTO_FORMATS)
    with pytest.raises(InvalidImageError, match="damaged"):
        prepare_image(still[:32], allowed=AGE_PHOTO_FORMATS)
    monkeypatch.setattr(service._settings, "max_image_pixels", 4000)
    with pytest.raises(ImageTooLargeError, match="Resize"):
        prepare_image(still, allowed=AGE_PHOTO_FORMATS)


@pytest.mark.parametrize(("width", "height"), [(4000, 3000), (3024, 4032), (4032, 3024)])
def test_default_grid_covers_whole_phone_photo_at_native_resolution(width, height):
    tiles, reduced = detection_tiles(width, height, 20)
    assert not reduced and len(tiles) == 20
    for face in ((10, 12), (width - 110, height - 110), (980, height - 110), (980, 980)):
        assert any(
            x <= face[0] and y <= face[1] and x2 >= face[0] + 100 and y2 >= face[1] + 100
            for x, y, x2, y2 in tiles
        )
    budgeted, reduced = detection_tiles(width, height, 8)
    assert reduced and len(budgeted) <= 8
    assert budgeted[-1][2:] == (width, height)


def test_empty_native_detection_that_returns_late_is_incomplete(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    clock = [monotonic()]
    monkeypatch.setattr(provider, "monotonic", lambda: clock[0])
    deadline = clock[0] + 1

    def detect(_):
        clock[0] = deadline + 1
        return np.empty((0, 15)), 0

    monkeypatch.setattr(runtime, "_detect_view", detect)
    result = runtime.scan(
        np.zeros((32, 32, 3), np.uint8), max_faces=1, max_tiles=1, deadline=deadline
    )
    assert result.faces == [] and result.reasons == [MinorDetectionReason.TIME_LIMIT]


def test_decode_time_counts_toward_processing_budget(monkeypatch):
    image = Image.new("RGB", (32, 48))
    raw = heif_bytes(image)
    clock = [0.0]
    monkeypatch.setattr(service, "monotonic", lambda: clock[0])
    real_decode = service.decode_image

    def slow(*args, **kwargs):
        result = real_decode(*args, **kwargs)
        clock[0] = 1000.0
        return result

    def load_model():
        pytest.fail("Decode exhausted the processing budget")

    monkeypatch.setattr(service, "decode_image", slow)
    monkeypatch.setattr(service, "_get_provider", load_model)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(raw)
    details = error.value.diagnostics
    assert error.value.status_code == 504
    assert (details["width"], details["height"]) == image.size
    assert not details["analysis_complete"]
    assert MinorDetectionReason.TIME_LIMIT in details["reasons"]


def test_age_model_input_preserves_16_bit_grayscale_range(monkeypatch):
    output = BytesIO()
    ramp = np.array([[0, 128, 256, 4096, 32768, 65535]], dtype=np.uint16)
    Image.fromarray(ramp).save(output, format="PNG")

    class Backend:
        def scan(self, rgb, **_):
            assert rgb.shape == (1, 6, 3)
            np.testing.assert_array_equal(rgb[0, :, 0], [0, 0, 1, 16, 128, 255])
            np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])
            return FaceScan([], [])

    monkeypatch.setattr(service, "_get_provider", Backend)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(output.getvalue())
    assert error.value.code == "minor_detection_no_face"


def test_cross_tile_nms_prefers_intact_face(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    rows = iter(
        [[], [[950, 290, 90, 100, *([0] * 10), 0.99]], [[174, 290, 90, 100, *([0] * 10), 0.9]]]
    )
    monkeypatch.setattr(runtime, "_detect_view", lambda _: (np.asarray(next(rows)), 0))
    scan = runtime.scan(
        np.zeros((700, 1800, 3), np.uint8),
        max_faces=10,
        max_tiles=20,
        deadline=monotonic() + 10,
    )
    assert len(scan.faces) == 1 and not scan.faces[0].clipped
    assert scan.faces[0].box == (950, 290, 90, 100) and scan.faces[0].score == 0.9
