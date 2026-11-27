from __future__ import annotations

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest


@pytest.fixture
def downloader(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_nudity_model.py"
    spec = importlib.util.spec_from_file_location("nudity_model_download_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = b"test ONNX weights\x00\x01\x02"
    monkeypatch.setattr(module, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(module, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    return module, payload


def test_verified_cached_weights_do_not_access_network(downloader, monkeypatch, tmp_path):
    module, payload = downloader
    output = tmp_path / "640m.onnx"
    output.write_bytes(payload)

    def unexpected_request(*args, **kwargs):
        pytest.fail("Verified cache should not access the network")

    monkeypatch.setattr(module.urllib.request, "urlopen", unexpected_request)
    assert module.download_model(output) == output
    assert output.read_bytes() == payload
    assert list(tmp_path.glob("*.part")) == []


def test_download_replaces_existing_file_only_after_verification(downloader, monkeypatch, tmp_path):
    module, payload = downloader
    output = tmp_path / "640m.onnx"
    old_content = b"old unverified weights"
    output.write_bytes(old_content)
    requests = []

    class ObservedResponse(io.BytesIO):
        def read(self, size=-1):
            assert output.read_bytes() == old_content
            return super().read(size)

    def request_model(request, timeout):
        requests.append(request)
        assert request.full_url == module.MODEL_URL
        assert request.get_header("Accept") == "application/octet-stream"
        assert timeout == 60
        return ObservedResponse(payload)

    monkeypatch.setattr(module.urllib.request, "urlopen", request_model)
    assert module.download_model(output) == output
    assert len(requests) == 1
    assert output.read_bytes() == payload
    assert output.stat().st_mode & 0o777 == 0o644
    assert list(tmp_path.glob("*.part")) == []


@pytest.mark.parametrize("failure", ["sha256", "html", "oversized", "truncated"])
@pytest.mark.parametrize("existing", [False, True])
def test_bad_download_never_publishes_or_overwrites_weights(
    downloader, monkeypatch, tmp_path, failure, existing
):
    module, payload = downloader
    output = tmp_path / "assets" / "640m.onnx"
    old_content = b"old weights"
    if existing:
        output.parent.mkdir()
        output.write_bytes(old_content)
    responses = {
        "sha256": b"x" * len(payload),
        "html": b"<html>login</html>",
        "oversized": payload + b"x",
        "truncated": payload[:-1],
    }
    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(responses[failure])
    )
    message = "exceeds its pinned size" if failure == "oversized" else "integrity check failed"
    with pytest.raises(ValueError, match=message):
        module.download_model(output)
    if existing:
        assert output.read_bytes() == old_content
    else:
        assert not output.exists()
    assert list(output.parent.glob("*.part")) == []


def test_interrupted_stream_cleans_temporary_file_and_preserves_previous_weights(
    downloader, monkeypatch, tmp_path
):
    module, payload = downloader
    output = tmp_path / "640m.onnx"
    output.write_bytes(b"previous weights")

    class InterruptedResponse(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("connection interrupted")
            return super().read(len(payload) // 2)

    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *a, **kw: InterruptedResponse(payload)
    )
    with pytest.raises(OSError, match="connection interrupted"):
        module.download_model(output)
    assert output.read_bytes() == b"previous weights"
    assert list(tmp_path.glob("*.part")) == []
