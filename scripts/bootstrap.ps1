param([string]$BootstrapPython = 'python')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    # pip --target never modifies the bootstrap interpreter's packages.
    $uvPath = Join-Path $projectRoot '.tools/bootstrap/bin/uv.exe'
    if (-not (Test-Path -LiteralPath $uvPath)) {
        & $BootstrapPython -m pip install --target .tools/bootstrap uv==0.9.7
        if ($LASTEXITCODE -ne 0) { throw 'uv bootstrap failed' }
    }
    & $uvPath python install 3.12.12 --install-dir .tools/python --no-bin --no-registry --cache-dir .cache/uv
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed' }
    $projectPython = Join-Path $projectRoot '.tools/python/cpython-3.12.12-windows-x86_64-none/python.exe'
    & $uvPath sync --frozen --python $projectPython --cache-dir .cache/uv
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    & ./.venv/Scripts/python.exe --version
    if ($LASTEXITCODE -ne 0) { throw 'venv validation failed' }
} finally {
    Pop-Location
}
