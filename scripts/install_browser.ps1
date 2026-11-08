$ErrorActionPreference = 'Stop'
$phase2Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $phase2Root
try {
    $env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $phase2Root '.tools/playwright'
    & ./.venv/Scripts/python.exe -m playwright install chromium
    if ($LASTEXITCODE -ne 0) { throw 'Chromium installation failed' }
} finally {
    Pop-Location
}
