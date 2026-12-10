"""Prepare pinned, verified local age-detection weights; never called at runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

ASSETS = (
    Path(__file__).resolve().parents[1] / "src/sonakit/capabilities/image_minor_detection/assets"
)
SOURCES = Path(__file__).resolve().parents[1] / "vendor/mivolo-runtime"


def download_models(
    output: Path = ASSETS,
    manifest: Path = ASSETS / "manifest.json",
    source_root: Path = SOURCES,
) -> None:
    bundle = json.loads(manifest.read_text())
    # Code is vendored unmodified in Git; validate it before any model download.
    for name, spec in bundle["source_artifacts"].items():
        path = source_root / name
        if (
            not path.is_file()
            or path.stat().st_size != spec["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"{name}: pinned official source integrity check failed")
    artifacts = {
        name: spec for name, spec in bundle["artifacts"].items() if "generated_from" not in spec
    }
    artifacts.update(bundle.get("build_artifacts", {}))
    output.mkdir(parents=True, exist_ok=True)
    for name, spec in artifacts.items():
        target = output / name
        if target.is_file() and target.stat().st_size == spec["size"]:
            with target.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() == spec["sha256"]:
                    print(f"Verified {name}", flush=True)
                    continue
        temporary = None
        try:
            request = urllib.request.Request(
                spec["url"], headers={"User-Agent": "SonaKit-model-build"}
            )
            digest = hashlib.sha256()
            total = 0
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                tempfile.NamedTemporaryFile(dir=output, suffix=".part", delete=False) as dest,
            ):
                temporary = Path(dest.name)
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > spec["size"]:
                        raise ValueError(f"{name}: download exceeds pinned size")
                    digest.update(chunk)
                    dest.write(chunk)
            if total != spec["size"] or digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"{name}: integrity check failed")
            temporary.chmod(0o644)
            temporary.replace(target)
            print(f"Verified {name}", flush=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS)
    parser.add_argument("--manifest", type=Path, default=ASSETS / "manifest.json")
    parser.add_argument("--source-root", type=Path, default=SOURCES)
    args = parser.parse_args()
    download_models(args.output, args.manifest, args.source_root)
