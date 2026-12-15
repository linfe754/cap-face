"""Run the pinned local FaceFusion checkout using this project's uv environment."""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import onnxruntime as ort

root = Path(__file__).resolve().parents[1]
vendor = root / "work" / "vendor" / "facefusion"
os.chdir(vendor)
sys.path.insert(0, str(vendor))
ort.preload_dlls(directory="")

from facefusion import core

core.cli()
