# Pinned official MiVOLO v2 runtime sources

This directory packages the unmodified official inference implementation as the local
`sonakit-mivolo-runtime` dependency. It is not a compatibility shim or alternate model.
The `pyproject.toml` and the empty `mivolo_v2/__init__.py` package namespace are maintained
by SonaKit; all implementation `.py` files are byte-for-byte upstream sources.

Sources and licensing:

- `mivolo/`: https://github.com/WildChlamydia/MiVOLO/tree/37475e3f8818b5f22448003feec3e64b01bfb188,
  copyright Irina Tolstykh and Maksim Kuprashevich, Apache-2.0 (`LICENSE-APACHE-2.0.txt`).
- `mivolo_v2/`: https://huggingface.co/iitolstykh/mivolo_v2/tree/e8bdd8aec21ae468cbfe73b41f52550105ad8fbf,
  official HF configuration, model and processor classes. The HF repository is marked
  CC-BY-NC-4.0 (`LICENSE-CC-BY-NC-4.0.html`, `MODEL-CARD.md`). Commercial use requires
  separate authorization; development here does not establish such authorization.

The complete file list, original fixed-revision URLs, byte sizes and SHA-256 hashes are
in `src/sonakit/capabilities/image_minor_detection/assets/manifest.json`. The preparation script
verifies the vendored files; runtime verifies the installed files before importing
implementation modules. Do not run formatters or apply patches to upstream files.
An upstream change requires a deliberate source/revision/hash update and validation.

Only inference modules are included. Detection uses the pinned YOLO ONNX model in the
application provider; the upstream tracker, CLI, data-loading and training modules are
not part of this package. Core dependencies match the official
v2 requirements: PyTorch 2.5.1, torchvision 0.20.1, timm 0.8.13.dev0, Transformers 4.51.0
and accelerate 1.8.1. These versions work together without runtime modifications.

SonaKit statically imports the official classes and loads local Safetensors with
`local_files_only=True`; it does not use `AutoModel`/remote dynamic module loading.
The official `mivolo.data.misc.assign_faces` associates detected faces with people using
one-to-one overlap matching. The application masks faces and other people in the paired
body crop, then passes both BGR crops through the official image processor. The six-channel
architecture is preserved. A missing or unusable body uses the official
`processor(images=[None])` representation; no body crop is fabricated.

The official network also contains a gender head; SonaKit exposes only the age output.
No gender confidence is repurposed as age confidence. There is no model fallback.
