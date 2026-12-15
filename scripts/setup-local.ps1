param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$vendorPath = Join-Path $projectRoot 'work\vendor\facefusion'
$revision = 'decc6c9d8f8e014878624452c6e8fe208726b4ec'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.uv-cache'
uv sync --project $projectRoot --locked
if ($LASTEXITCODE) { throw 'uv sync failed' }
if (-not (Test-Path -LiteralPath $vendorPath)) {
    git clone https://github.com/facefusion/facefusion.git $vendorPath
    if ($LASTEXITCODE) { throw 'FaceFusion clone failed' }
    git -C $vendorPath checkout --detach $revision
    if ($LASTEXITCODE) { throw 'FaceFusion checkout failed' }
}
$actual = git -C $vendorPath rev-parse HEAD
if ($actual -ne $revision) { throw "Unexpected FaceFusion revision: $actual" }
Write-Output 'Local tools ready. Weights download on first use; processing runs locally.'
