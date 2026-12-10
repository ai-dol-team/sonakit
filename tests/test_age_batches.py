from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from sonakit.capabilities.image_age_estimation.models import InferenceMode
from sonakit.capabilities.image_age_estimation.provider import (
    AGE_BATCH_SIZE,
    ASSETS,
    MANIFEST,
    AgeEstimate,
    LocalAgeProvider,
    PersonCandidate,
    age_batch_memory,
    validate_age_outputs,
)


@pytest.mark.parametrize(
    "ages",
    [
        np.array([20, 30]),
        np.array([[20, 30]]),
        np.array([[20], [np.nan]]),
        np.array([[20], [123]]),
        np.array([[-1], [30]]),
        np.array([[20], [np.inf]]),
    ],
)
def test_invalid_batch_outputs_reject_the_entire_batch(ages):
    with pytest.raises(ValueError, match="MiVOLO v2"):
        validate_age_outputs(ages, 2)


def test_batch_keeps_missing_modality_and_skipped_person_order():
    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    from mivolo_v2.mivolo_image_processor import MiVOLOImageProcessor

    runtime._processor = MiVOLOImageProcessor()
    calls = []

    def forward(*, faces_input, body_input):
        calls.append((faces_input, body_input))
        assert faces_input.is_contiguous(memory_format=torch.channels_last)
        assert body_input.is_contiguous(memory_format=torch.channels_last)
        return SimpleNamespace(age_output=torch.tensor([[22.5]]))

    runtime._age = forward
    rgb = np.full((150, 150, 3), 100, dtype=np.uint8)
    skipped = PersonCandidate(None, (0, 0, 20, 20), None, 0.9)
    face = PersonCandidate((30, 30, 30, 30), None, 0.9, None)
    result = runtime.estimate_batch(rgb, [skipped, face])
    assert result == [None, AgeEstimate(22.5, InferenceMode.FACE_ONLY)]
    assert len(calls) == 1
    assert calls[0][0].shape == (1, 3, 384, 384)
    assert runtime.estimate_batch(rgb, [skipped, skipped]) == [None, None]
    assert runtime.estimate_batch(rgb, []) == []
    assert len(calls) == 1
    with pytest.raises(ValueError, match="batch size"):
        runtime.estimate_batch(rgb, [face] * (AGE_BATCH_SIZE + 1))


def test_two_people_share_one_model_forward_with_correct_output_order():
    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    from mivolo_v2.mivolo_image_processor import MiVOLOImageProcessor

    runtime._processor = MiVOLOImageProcessor()
    calls = []

    def forward(*, faces_input, body_input):
        calls.append(faces_input.shape[0])
        assert body_input.shape[0] == 2
        return SimpleNamespace(age_output=torch.tensor([[22.5], [45.25]]))

    runtime._age = forward
    rgb = np.full((150, 150, 3), 100, dtype=np.uint8)
    face = PersonCandidate((30, 30, 30, 30), None, 0.9, None)
    body = PersonCandidate(None, (0, 0, 130, 130), None, 0.9)
    assert runtime.estimate_batch(rgb, [body, face]) == [
        AgeEstimate(22.5, InferenceMode.BODY_ONLY),
        AgeEstimate(45.25, InferenceMode.FACE_ONLY),
    ]
    assert calls == [2]
    assert age_batch_memory(2) == 2 * age_batch_memory(1)
    with pytest.raises(ValueError):
        age_batch_memory(AGE_BATCH_SIZE + 1)


@pytest.mark.skipif(
    not all((ASSETS / name).is_file() for name in MANIFEST["artifacts"]),
    reason="Prepare verified age models to enable real inference",
)
def test_real_channels_last_batch_matches_individual_nchw_across_modalities():
    runtime = LocalAgeProvider(ASSETS)
    fixture = Path(__file__).parent / "fixtures/age/astronaut.png"
    with Image.open(fixture) as photo:
        rgb = np.asarray(photo.convert("RGB"))
    face = cv2.cvtColor(rgb[69:185, 177:275], cv2.COLOR_RGB2BGR)
    body = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    modes = [(face, None), (None, body), (face, body)]
    runtime._age.to(memory_format=torch.contiguous_format)
    reference = []
    for f, b in modes:
        face_input = runtime._processor(images=[f])["pixel_values"]
        body_input = runtime._processor(images=[b])["pixel_values"]
        with torch.inference_mode():
            output = runtime._age(faces_input=face_input, body_input=body_input)
        reference.append(float(output.age_output[0, 0]))
    runtime._age.to(memory_format=torch.channels_last)
    for indices in ((0, 1), (2, 0), (1,)):
        actual = runtime._infer_batch(
            [modes[i][0] for i in indices], [modes[i][1] for i in indices]
        )
        assert actual == pytest.approx([reference[i] for i in indices], abs=1e-3)
