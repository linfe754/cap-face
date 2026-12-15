# Local full-head relighting environment

This isolated uv project adds CUDA PyTorch, Diffusers, and Transformers to the
existing local ONNX compositing workflow. The main face-swap environment and
finished 23-second video remain separate.

Implementation is adapted from the official IC-Light foreground-conditioned
demo: https://github.com/lllyasviel/IC-Light
Upstream reference commit: bcf3f29ca85be8a4686215f477b546f5030be8b7.

Reproduction order (operated by the assistant for this project):

1. Main project: scripts/full_head_still.py
2. This environment: uv sync --project head_lab --locked
3. Main project: scripts/download_head_relight.py, scripts/record_head_models.py
4. This environment: scripts/prepare_head_relight.py
5. This environment: scripts/relight_head_local.py
6. Main project: scripts/refine_head_identity.py
7. Optional frontal comparison: scripts/prepare_head_relight_front.py, then set
   HEAD_RELIGHT_WORK=head_relight_front for relight_head_local.py and
   refine_head_identity.py.
8. Main project: scripts/restore_costume_collar.py and scripts/publish_head_refinement.py

Set UV_CACHE_DIR to the repository's .uv-cache directory. Clear HEAD_RELIGHT_WORK for the default
current-photo variant. No Gradio server, hosted inference, or image upload is used.
The inference script sets HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE and loads only
local model paths.

The base Realistic Vision weights and IC-Light additive checkpoint are downloaded
from their public Hugging Face repositories. Pinned source revisions, four weight
SHA-256 checksums, and model cards are under models/head_relight (excluded from Git).
Review the base/auxiliary model terms before redistribution or commercial use.

Torch 2.6.0 cu124 was verified on the RTX 4070 Laptop GPU. The relighting pass used
about 2.85 GiB of allocated GPU memory at 512x704. The initial still experiment was later extended to a short motion sequence.
Geometry, lighting, and expression continuity remain experimental.

## Pose transfer addition

The head_lab lockfile now also includes rich and einops for the official
LivePortrait core wrapper. Inference uses the existing local ONNX landmarks for
cropping, avoiding the separate upstream UI and face-detection environments.

Download: scripts/download_head_pose.py (public weights only).
Main environment: scripts/prepare_head_pose.py.
head_lab: scripts/transfer_head_pose.py.
Main environment: scripts/prepare_posed_head.py.
Then set HEAD_RELIGHT_WORK=head_relight_pose for relight_head_local.py in head_lab
and refine_head_identity.py in the main environment. Restore the costume collar
and publish using publish_pose_correction.py.

Pose diagnostics: prepare_pose_check.py (main) then measure_head_pose.py (head_lab).
These are historical still-stage instructions. Later batch motion stages are
recorded in ../docs/experiment-history.md. No media or checkpoints are supplied.
