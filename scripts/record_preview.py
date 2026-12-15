"""Record local runtime and model checksums for this still experiment."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
ort.preload_dlls(directory="")
models = ROOT / "work/vendor/facefusion/.assets/models"
session = ort.InferenceSession(
    str(models / "hyperswap_1a_256.onnx"), providers=["CUDAExecutionProvider"]
)
if session.get_providers()[0] != "CUDAExecutionProvider":
    raise RuntimeError("Swap model fell back to CPU")
inventory = []
for path in sorted(models.glob("*.onnx")):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    inventory.append({"file": path.name, "bytes": path.stat().st_size, "sha256": checksum})
report = {
    "experiment": "frame90-local-preview-v1",
    "date": "2026-11-27",
    "backend": "https://github.com/facefusion/facefusion",
    "backend_commit": "decc6c9d8f8e014878624452c6e8fe208726b4ec",
    "model_download_source": "https://github.com/facefusion/facefusion-assets/releases",
    "source": "references/IMG_2473.jpg",
    "target": "work/trial_frames/frame_0090.png",
    "model": "hyperswap_1a_256",
    "providers_verified": session.get_providers(),
    "packages": {name: importlib.metadata.version(name) for name in (
        "onnxruntime-gpu", "numpy", "opencv-python", "scipy", "onnx"
    )},
    "mask": "scripts/refine_frame90.py; manually traced, valid only for frame 90",
    "validation": "Pixels outside the selected skin mask equal the original exactly.",
    "limitations": [
        "Still only; no tracking or temporal validation.",
        "Slight smile transferred from source; expression needs refinement.",
        "Model and movie terms require review before portfolio publication.",
    ],
    "model_inventory": inventory,
}
(ROOT / "output/frame_0090_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Actual swap-model providers:", session.get_providers())
