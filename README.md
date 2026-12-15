# Cap Face - My First Vibe Coding Project

**Delegating the Code, Owning the Decisions.**

I used Codex to build a local video face-replacement pipeline without manually
writing or running code. My data science and engineering experience informed
the problem framing, experiments, evaluation, and decisions about what to
refine, reject, or stop. Codex proposed technical solutions, implemented them,
and ran the processing.

The goal was to replace Captain America's face with mine in a selected movie
scene. The project explored how much of building a solution lies in defining
the problem and judging the result, alongside writing the code.

**Code and documentation only:** no input footage, photographs, generated
media, face embeddings, or model weights are published.

## Results

- **Face replacement:** user-accepted result within a 23-second scene,
  retaining the helmet and costume.
- **Full-head replacement:** a separate 3.3-second experiment involving pose
  transfer and relighting; neck/collar and temporal artifacts remained.
- **Color stabilization:** reduced measured rapid color fluctuation in the
  head trial. This diagnostic does not establish overall visual quality.

All media inference ran locally on an RTX 4070 Laptop GPU with 8 GB VRAM.
Codex assisted development; the pipeline used no hosted media generation.
These outcomes were reviewed locally; media evidence is excluded from this repo.

## Key technologies

| Technology | Role |
| --- | --- |
| Python 3.12, uv | Locked environments and script execution |
| CUDA, ONNX Runtime GPU | Local accelerated model inference |
| FaceFusion / HyperSwap | Face replacement |
| RetinaFace, 2DFAN4, ArcFace, BiSeNet | Detection, landmarks, identity features, and segmentation |
| OpenCV, NumPy, SciPy | Optical-flow tracking, masks, compositing, and temporal smoothing |
| LivePortrait | Head pose and expression transfer |
| IC-Light, PyTorch, Diffusers | Neural relighting |
| FFmpeg / FFprobe | Extraction, assembly, encoding, and media checks |

The face-only pipeline combines a fixed reference identity with tracked facial
masks and targeted eye correction. The full-head experiment adds pose transfer,
relighting, background cleanup, and neck/collar compositing.

Pretrained models supplied the underlying capabilities. The project contribution
is their integration, custom tracking and compositing, evaluation, and iterative
problem-solving workflow.

## Validation

Local exports passed full decoding and frame-count checks. Copied audio hashes
matched the source, and lossless intermediates checked unchanged regions.
Relevant Python scripts passed Ruff. Visual acceptance was personal review,
rather than independent validation or a production-quality claim.

## Setup and repository

Requires Windows, Python 3.12, uv, an NVIDIA GPU, and FFmpeg/FFprobe.

~~~powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
uv sync --locked
uv run cap-face doctor
uv run cap-face --help
~~~

The main environment handles ONNX inference; [head_lab](head_lab/README.md)
isolates head animation and relighting dependencies.

- **src/cap_face/**: diagnostics and media-inspection CLI.
- **scripts/**: setup, rendering, corrections, and assembly.
- **docs/**: [experiment history](docs/experiment-history.md) and
  [model provenance](docs/model-provenance.json).

This is a scene-specific prototype, not a turnkey application. Rendering scripts
depend on private assets, intermediate frames, and manually chosen masks.
Dependency setup alone cannot reproduce the original experiment. Use permitted
footage and consenting references; adapt the masks to your own material.
Private assets and participant-specific variants remain excluded from Git.

## Credits and licensing

Built with [FaceFusion](https://github.com/facefusion/facefusion),
[LivePortrait](https://github.com/KwaiVGI/LivePortrait), and
[IC-Light](https://github.com/lllyasviel/IC-Light).
See [third-party notices](THIRD_PARTY_NOTICES.md) for adaptation credits and terms.

Code and model licences are separate; some auxiliary weights have noncommercial
restrictions. No footage or weights are redistributed. A licence for this
project's original code has not yet been selected.
