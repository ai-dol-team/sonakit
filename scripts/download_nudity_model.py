"""Fetch the pinned official NudeNet 640m release asset before building or starting SonaKit."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

# Official release: https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights
# Use the GitHub asset API because browser download URLs may redirect to a login page.
MODEL_URL = "https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019"
MODEL_SHA256 = "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb"
MODEL_SIZE = 103_538_690
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "src/sonakit/capabilities/image_nudity/assets/640m.onnx"
)


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download_model(output: Path = DEFAULT_OUTPUT) -> Path:
    if output.is_file() and output.stat().st_size == MODEL_SIZE and _digest(output) == MODEL_SHA256:
        print(f"Verified NudeNet 640m: {output}", flush=True)
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"Accept": "application/octet-stream", "User-Agent": "SonaKit-model-build"},
        )
        print("Downloading pinned NudeNet 640m model (103538690 bytes)...", flush=True)
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            tempfile.NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as target,
        ):
            temporary = Path(target.name)
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MODEL_SIZE:
                    raise ValueError("The downloaded NudeNet model exceeds its pinned size.")
                target.write(chunk)
        if temporary.stat().st_size != MODEL_SIZE or _digest(temporary) != MODEL_SHA256:
            raise ValueError("NudeNet model integrity check failed (size or SHA-256 mismatch).")
        temporary.chmod(0o644)
        temporary.replace(output)
        print(f"Verified NudeNet 640m: {output}", flush=True)
        return output
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    download_model(parser.parse_args().output)
