"""Export the pinned YOLO detector for offline ONNX Runtime inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def export_detector(source: Path, target: Path) -> tuple[int, str]:
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/sonakit-model-export")
    import onnx
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(1)
    detector = YOLO(str(source), task="detect")
    exported = Path(
        detector.export(
            format="onnx",
            imgsz=640,
            opset=17,
            dynamic=True,
            simplify=False,
            nms=False,
            device="cpu",
            batch=1,
        )
    )
    graph = onnx.load(exported)
    # Export timestamps are unrelated to the model and would prevent reproducible checksums.
    del graph.metadata_props[:]
    onnx.helper.set_model_props(
        graph,
        {
            "names": json.dumps(detector.names, sort_keys=True),
            "task": "detect",
            "input_max_edge": "640",
            "stride": "32",
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, target)
    return target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    source = args.directory / "yolov8x_person_face.pt"
    spec = manifest["build_artifacts"][source.name]
    if (
        source.stat().st_size != spec["size"]
        or hashlib.sha256(source.read_bytes()).hexdigest() != spec["sha256"]
    ):
        raise ValueError("YOLO source weights differ from the pinned manifest")
    target = args.directory / "yolov8x_person_face.onnx"
    size, digest = export_detector(source, target)
    expected = manifest["artifacts"][target.name]
    if size != expected["size"] or digest != expected["sha256"]:
        target.unlink()
        raise ValueError("Exported YOLO model differs from the pinned manifest")
    source.unlink()
    print(f"Verified {target.name}: {digest}")


if __name__ == "__main__":
    main()
