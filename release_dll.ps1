param(
    [string]$OutDir = "release_dll",
    [switch]$Clean,
    [switch]$NoBuild,
    [switch]$IncludePdb
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$targetDir = Join-Path $root $OutDir

if ($Clean -and (Test-Path $targetDir)) {
    Remove-Item -Recurse -Force $targetDir
}

if (-not $NoBuild) {
    & cargo build --release | Out-Null
}

$dllPath = Join-Path $root "target\release\allinone_onnx_ffi.dll"
$libPath = Join-Path $root "target\release\allinone_onnx_ffi.lib"
$pdbPath = Join-Path $root "target\release\allinone_onnx_ffi.pdb"

if (-not (Test-Path $dllPath)) {
    throw "DLL not found: $dllPath"
}

New-Item -ItemType Directory -Force $targetDir | Out-Null
New-Item -ItemType Directory -Force (Join-Path $targetDir "bin") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $targetDir "onnx") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $targetDir "python") | Out-Null

Copy-Item $dllPath (Join-Path $targetDir "bin") -Force
if (Test-Path $libPath) {
    Copy-Item $libPath (Join-Path $targetDir "bin") -Force
}
if ($IncludePdb -and (Test-Path $pdbPath)) {
    Copy-Item $pdbPath (Join-Path $targetDir "bin") -Force
}

$onnxSrc = Join-Path $root "onnx"
if (Test-Path $onnxSrc) {
    # Copy contents to avoid nested onnx/onnx in the package.
    $onnxDst = Join-Path $targetDir "onnx"
    if (Test-Path $onnxDst) {
        Remove-Item -Recurse -Force $onnxDst
    }
    New-Item -ItemType Directory -Force $onnxDst | Out-Null
    Copy-Item (Join-Path $onnxSrc "*") $onnxDst -Recurse -Force
    # Remove external data files if packed ONNX is present.
    Get-ChildItem -Path $onnxDst -Filter "*.onnx.data" -Recurse | Remove-Item -Force -ErrorAction SilentlyContinue
} else {
    Write-Warning "onnx directory not found: $onnxSrc"
}

$pySrc = Join-Path $root "src_dll\run_allinone_ffi.py"
if (Test-Path $pySrc) {
    Copy-Item $pySrc (Join-Path $targetDir "python") -Force
} else {
    Write-Warning "Python runner not found: $pySrc"
}

$readme = Join-Path $root "README.md"
if (Test-Path $readme) {
    Copy-Item $readme $targetDir -Force
}

$notices = Join-Path $root "THIRD_PARTY_NOTICES.md"
if (Test-Path $notices) {
    Copy-Item $notices $targetDir -Force
}

Write-Host "Package created at: $targetDir"
