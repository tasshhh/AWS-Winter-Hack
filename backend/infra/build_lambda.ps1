# Builds backend\dist\fogmode-lambda.zip for AWS Lambda (python3.12, x86_64). Offline except for downloading the
# pinned Linux wheels from PyPI: nothing is uploaded to AWS and no provider is called.
#
# Run from the repository root:
#   backend\infra\build_lambda.ps1 [-ModelPath <h4_v1.sqlite>] [-ModelSha256 <hex>] [-ModelIdentity <hex>] [-H6Path <h6_u1_v1.bin>] [-H6Sha256 <hex>]
#
#   -ModelPath      the read-only SQLite model (from backend\scripts\convert_h4_to_sqlite.py). It is validated BEFORE
#                   anything is touched, and is bundled as models/h4_v1.sqlite (= /var/task/models/h4_v1.sqlite).
#                   The file is only ever READ. It may live anywhere, including backend\dist.
#   -ModelSha256    optional: SHA-256 of the file (the converter prints it as "sqlite_sha256"). The build fails on mismatch.
#   -ModelIdentity  optional: manifest SHA-256 (the converter prints it as "model_identity"). The build fails on mismatch.
#   -H6Path         optional: the read-only H6 U1 residual binary (5,421,960 bytes). Validated BEFORE anything is
#                   touched, and bundled as models/h6_u1_v1.bin (= /var/task/models/h6_u1_v1.bin).
#   -H6Sha256       optional: expected SHA-256 of the H6 binary (defaults to the approved H6 U1 v1 digest).
#
# Only generated output is cleaned: backend\dist\package (staging) and the previous fogmode-lambda.zip. Nothing
# else under backend\dist is ever deleted.
param(
    [string]$ModelPath = "",
    [string]$ModelSha256 = "",
    [string]$ModelIdentity = "",
    [string]$H6Path = "",
    [string]$H6Sha256 = ""
)
$ErrorActionPreference = "Stop"
$backend = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $backend "dist"
$stage = Join-Path $dist "package"
$zip = Join-Path $dist "fogmode-lambda.zip"
$report = Join-Path $dist "fogmode-lambda.build.json"
$python = Join-Path $backend ".venv\Scripts\python.exe"
$verify = Join-Path $PSScriptRoot "verify_package.py"
if (-not (Test-Path $python)) { throw "backend\.venv is missing: create it first (python -m venv backend\.venv; install requirements)." }

# 1. Validate the model and optional H6 binary BEFORE any destructive step.
$model = $null
$modelInfo = $null
if ($ModelPath) {
    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) { throw "model file not found: $ModelPath" }
    $model = (Resolve-Path -LiteralPath $ModelPath).Path
    $vmodel = @($verify, "model", $model, "--forbid-under", $stage)  # a model inside the staging folder would be wiped by the build
    if ($ModelSha256) { $vmodel += @("--sha256", $ModelSha256) }
    if ($ModelIdentity) { $vmodel += @("--identity", $ModelIdentity) }
    $json = & $python @vmodel
    if ($LASTEXITCODE -ne 0) { throw "model validation failed (see message above); nothing was changed" }
    $modelInfo = $json | ConvertFrom-Json
    "model OK: sha256 $($modelInfo.sha256)  identity $($modelInfo.model_identity)  $($modelInfo.size_bytes) bytes"
}

$h6 = $null
$h6Info = $null
if ($H6Path) {
    if (-not (Test-Path -LiteralPath $H6Path -PathType Leaf)) { throw "H6 file not found: $H6Path" }
    $h6 = (Resolve-Path -LiteralPath $H6Path).Path
    $vh6 = @($verify, "h6", $h6, "--forbid-under", $stage)  # an H6 asset inside the staging folder would be wiped by the build
    if ($H6Sha256) { $vh6 += @("--sha256", $H6Sha256) }
    $h6Json = & $python @vh6
    if ($LASTEXITCODE -ne 0) { throw "H6 validation failed (see message above); nothing was changed" }
    $h6Info = $h6Json | ConvertFrom-Json
    "H6 OK: sha256 $($h6Info.sha256)  $($h6Info.size_bytes) bytes"
}

# 2. Clean only what this script generates. Guard the paths so a wrong variable can never delete something else.
New-Item -ItemType Directory -Force $dist | Out-Null
if ((Split-Path -Leaf $stage) -ne "package" -or (Split-Path -Parent $stage) -ne $dist) { throw "unexpected staging path: $stage" }
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
foreach ($old in @($zip, $report)) { if (Test-Path $old) { Remove-Item $old -Force } }
New-Item -ItemType Directory -Force $stage | Out-Null

# 3. Runtime dependencies only, as Linux wheels (pydantic-core is compiled). boto3 is already in the Lambda runtime.
$deps = @("fastapi==0.168.3", "pydantic==2.14.4", "httpx==0.29.0", "tzdata==2026.6", "mangum==0.22.0")
& $python -m pip install --quiet --target $stage --platform manylinux2014_x86_64 --implementation cp `
    --python-version 3.12 --only-binary=:all: --upgrade @deps
if ($LASTEXITCODE -ne 0) { throw "pip failed" }

Copy-Item (Join-Path $backend "app") (Join-Path $stage "app") -Recurse
if ($model) {
    New-Item -ItemType Directory -Force (Join-Path $stage "models") | Out-Null
    Copy-Item -LiteralPath $model (Join-Path $stage "models\h4_v1.sqlite")  # a COPY: the source is never moved or deleted
}
if ($h6) {
    New-Item -ItemType Directory -Force (Join-Path $stage "models") | Out-Null
    Copy-Item -LiteralPath $h6 (Join-Path $stage "models\h6_u1_v1.bin")  # a COPY: the source is never moved or deleted
}
Get-ChildItem $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem $stage -Recurse -Directory -Filter "*.dist-info" | Remove-Item -Recurse -Force

# 4. Zip. Python's zipfile writes forward-slash paths (Windows PowerShell's Compress-Archive writes backslashes, which
#    Linux cannot import).
& $python -c "import os, sys, zipfile
root, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, _, files in os.walk(root):
        for name in files:
            full = os.path.join(d, name)
            z.write(full, os.path.relpath(full, root).replace(os.sep, '/'))" $stage $zip
if ($LASTEXITCODE -ne 0) { throw "zip failed" }

# 5. Verify the real ZIP: the model (and optional H6 asset) are inside and byte-for-byte identical to their sources.
$vzip = @($verify, "zip", $zip)
if ($model) { $vzip += $model }
if ($h6) { $vzip += @("--h6", $h6) }
$zipJson = & $python @vzip
if ($LASTEXITCODE -ne 0) { throw "package verification failed; do not deploy this ZIP" }
$zipInfo = $zipJson | ConvertFrom-Json
$zipSha = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
[pscustomobject]@{
    zip = $zip; zip_sha256 = $zipSha; zip_bytes = (Get-Item $zip).Length
    model = $modelInfo; h6 = $h6Info; verified = $zipInfo
} | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $report
"{0}  ({1:N1} MB)  sha256 {2}" -f $zip, ((Get-Item $zip).Length / 1MB), $zipSha
if ($model) { "verified: models/h4_v1.sqlite in the ZIP is byte-identical to $model" } else { "built WITHOUT a model (fixture/baseline only)" }
if ($h6) { "verified: models/h6_u1_v1.bin in the ZIP is byte-identical to $h6" }
