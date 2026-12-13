param(
    [switch]$SkipFrontendBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $SkipFrontendBuild) {
    Write-Host "Building React frontend..."
    Set-Location "$Root\frontend"
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    Set-Location $Root
}

Write-Host "Generating application icon..."
.\.venv\Scripts\python.exe scripts\generate_icon.py
if ($LASTEXITCODE -ne 0) { throw "Icon generation failed." }

Write-Host "Cleaning previous build outputs..."
if (Test-Path "$Root\build") { Remove-Item -Recurse -Force "$Root\build" }
if (Test-Path "$Root\dist") { Remove-Item -Recurse -Force "$Root\dist" }
if (Test-Path "$Root\portable_dist") { Remove-Item -Recurse -Force "$Root\portable_dist" }

Write-Host "Running PyInstaller..."
.\.venv\Scripts\pyinstaller.exe --noconfirm LocalAISemanticSearchStudio.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }

$PortableRoot = "$Root\portable_dist\LocalAISemanticSearchStudio"
New-Item -ItemType Directory -Force -Path $PortableRoot | Out-Null
Copy-Item -Recurse -Force "$Root\dist\LocalAISemanticSearchStudio\*" $PortableRoot
New-Item -ItemType Directory -Force -Path "$PortableRoot\data" | Out-Null
Copy-Item "$Root\LICENSE" "$PortableRoot\LICENSE.txt"
Copy-Item "$Root\THIRD_PARTY_NOTICES.md" "$PortableRoot\THIRD_PARTY_NOTICES.md"

@"
Local AI Semantic Search Studio v1.0.0 — Windows x64 Portable
=============================================================

1. Double-click LocalAISemanticSearchStudio.exe
2. Wait a few seconds for the local server (http://127.0.0.1:8420) to launch your browser.
3. All collections, indexes, and downloaded model weights are stored locally inside .\data\
4. No model weights are pre-bundled; download open-weight models in the Model Library tab.
5. Press Ctrl+C in the console window to shut down cleanly.
"@ | Set-Content -Encoding UTF8 "$PortableRoot\PORTABLE_README.txt"

$ZipPath = "$Root\portable_dist\LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip"
Write-Host "Compressing portable archive via Zip64 packager..."
.\.venv\Scripts\python.exe scripts\package_zip.py
if ($LASTEXITCODE -ne 0) { throw "Portable ZIP packaging failed." }
