# Builds backend\dist\fogmode-lambda.zip for AWS Lambda (python3.12, x86_64). Offline: nothing is uploaded.
# Run from the repository root:  backend\infra\build_lambda.ps1 [-ModelPath path\to\h4_v1.sqlite]
param([string]$ModelPath = "")  # optional read-only SQLite model, bundled as /var/task/models/h4_v1.sqlite
$ErrorActionPreference = "Stop"
$backend = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $backend "dist"
$stage = Join-Path $dist "package"
$zip = Join-Path $dist "fogmode-lambda.zip"
$python = Join-Path $backend ".venv\Scripts\python.exe"

if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

# Runtime dependencies only, as Linux wheels (pydantic-core is compiled). boto3 is already in the Lambda runtime.
$deps = @("fastapi==0.168.3", "pydantic==2.14.4", "httpx==0.29.0", "tzdata==2026.6", "mangum==0.22.0")
& $python -m pip install --quiet --target $stage --platform manylinux2014_x86_64 --implementation cp `
    --python-version 3.12 --only-binary=:all: --upgrade @deps
if ($LASTEXITCODE -ne 0) { throw "pip failed" }

Copy-Item (Join-Path $backend "app") (Join-Path $stage "app") -Recurse
if ($ModelPath) {
    if (-not (Test-Path $ModelPath)) { throw "model file not found: $ModelPath" }
    New-Item -ItemType Directory -Force (Join-Path $stage "models") | Out-Null
    Copy-Item $ModelPath (Join-Path $stage "models\h4_v1.sqlite")
}
Get-ChildItem $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem $stage -Recurse -Directory -Filter "*.dist-info" | Remove-Item -Recurse -Force

# Python's zipfile writes forward-slash paths (Windows PowerShell's Compress-Archive writes backslashes, which Linux cannot import).
& $python -c "import os, sys, zipfile
root, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, _, files in os.walk(root):
        for name in files:
            full = os.path.join(d, name)
            z.write(full, os.path.relpath(full, root).replace(os.sep, '/'))" $stage $zip
if ($LASTEXITCODE -ne 0) { throw "zip failed" }
"{0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
