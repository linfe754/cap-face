param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $projectRoot '.uv-cache'
uv run --project $projectRoot python (Join-Path $PSScriptRoot 'run_facefusion.py') headless-run -s (Join-Path $projectRoot 'references\IMG_2473.jpg') -t (Join-Path $projectRoot 'work\trial_frames\frame_0090.png') -o (Join-Path $projectRoot 'output\frame_0090_swap_raw.png') --processors face_swapper --face-swapper-model hyperswap_1a_256 --face-detector-model retinaface --face-landmarker-model 2dfan4 --face-selector-mode one --execution-providers cuda --execution-thread-count 1 --download-providers github --log-level debug
if ($LASTEXITCODE) { throw 'Local swap failed; inspect the diagnostic output' }
uv run --project $projectRoot python (Join-Path $PSScriptRoot 'refine_frame90.py')
if ($LASTEXITCODE) { throw 'Helmet refinement failed' }
uv run --project $projectRoot python (Join-Path $PSScriptRoot 'record_preview.py')
if ($LASTEXITCODE) { throw 'Runtime verification failed' }
