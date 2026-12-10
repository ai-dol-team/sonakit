import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def downloader(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/download_age_models.py"
    spec = importlib.util.spec_from_file_location("age_model_download_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = b"test age model weights"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source_artifacts": {},
                "artifacts": {
                    "age.onnx": {
                        "url": "https://example.test/pinned-revision/age.onnx",
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    },
                },
            }
        )
    )
    return module, payload, manifest, tmp_path / "output"


def test_cached_verified_age_models_do_not_use_network(downloader, monkeypatch):
    module, payload, manifest, output = downloader
    output.mkdir()
    (output / "age.onnx").write_bytes(payload)

    def fail(*args, **kwargs):
        pytest.fail("A verified model must not be downloaded again")

    monkeypatch.setattr(module.urllib.request, "urlopen", fail)
    module.download_models(output, manifest)


def test_age_model_download_publishes_atomically(downloader, monkeypatch):
    module, payload, manifest, output = downloader
    output.mkdir()
    target = output / "age.onnx"
    target.write_bytes(b"old weights")

    class Response(io.BytesIO):
        def read(self, count):
            assert target.read_bytes() == b"old weights"
            return super().read(count)

    def download(request, timeout):
        assert "pinned-revision" in request.full_url
        assert timeout == 60
        return Response(payload)

    monkeypatch.setattr(module.urllib.request, "urlopen", download)
    module.download_models(output, manifest)
    assert target.read_bytes() == payload
    assert list(output.glob("*.part")) == []


@pytest.mark.parametrize("failure", ["checksum", "truncated", "oversized", "interrupted"])
def test_failed_download_never_overwrites_existing_weights(downloader, monkeypatch, failure):
    module, payload, manifest, output = downloader
    output.mkdir()
    target = output / "age.onnx"
    target.write_bytes(b"old weights")

    class Interrupted(io.BytesIO):
        def read(self, count):
            if self.tell():
                raise OSError("interrupted")
            return super().read(3)

    responses = {
        "checksum": io.BytesIO(b"x" * len(payload)),
        "truncated": io.BytesIO(payload[:-1]),
        "oversized": io.BytesIO(payload + b"x"),
        "interrupted": Interrupted(payload),
    }
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *a, **kw: responses[failure])
    with pytest.raises((ValueError, OSError)):
        module.download_models(output, manifest)
    assert target.read_bytes() == b"old weights"
    assert list(output.glob("*.part")) == []


def test_modified_official_source_fails_before_download(downloader, monkeypatch, tmp_path):
    module, _, manifest, output = downloader
    bundle = json.loads(manifest.read_text())
    sources = tmp_path / "source"
    sources.mkdir()
    original = b"# official implementation\n"
    (sources / "model.py").write_bytes(b"# changed implementation\n")
    bundle["source_artifacts"] = {
        "model.py": {
            "size": len(original),
            "sha256": hashlib.sha256(original).hexdigest(),
        }
    }
    manifest.write_text(json.dumps(bundle))

    def fail(*args, **kwargs):
        pytest.fail("Source integrity must be checked before network access")

    monkeypatch.setattr(module.urllib.request, "urlopen", fail)
    with pytest.raises(ValueError, match="official source integrity"):
        module.download_models(output, manifest, sources)
    assert not output.exists()
