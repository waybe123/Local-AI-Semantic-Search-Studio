"""Create Windows x64 portable Zip64 archive, compute SHA-256, and split if > 1900 MB for GitHub Releases."""

from __future__ import annotations

import hashlib
import os
import sys
import zipfile
from pathlib import Path

CHUNK_LIMIT_BYTES = 1900 * 1024 * 1024  # 1,900 MiB (safely under GitHub's 2 GiB asset limit)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().upper()


def build_zip(portable_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()

    all_files = sorted(p for p in portable_dir.rglob("*") if p.is_file())
    total = len(all_files)
    print(f"Compressing {total} files from {portable_dir} -> {zip_path} ...", flush=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for idx, f in enumerate(all_files, start=1):
            arcname = f.relative_to(portable_dir.parent).as_posix()
            zf.write(f, arcname)
            if idx % 1000 == 0 or idx == total:
                print(f"  packed {idx}/{total} files", flush=True)


def split_if_needed(zip_path: Path) -> list[Path]:
    size = zip_path.stat().st_size
    size_mb = size / (1024 * 1024)
    print(f"Archive size: {size} bytes ({size_mb:.2f} MB)", flush=True)

    if size <= CHUNK_LIMIT_BYTES:
        return [zip_path]

    part_size = 1800 * 1024 * 1024
    parts: list[Path] = []
    with zip_path.open("rb") as src:
        idx = 1
        while True:
            part_path = zip_path.parent / f"{zip_path.name}.{idx:03d}"
            written = 0
            with part_path.open("wb") as dst:
                while written < part_size:
                    buf = src.read(min(8 * 1024 * 1024, part_size - written))
                    if not buf:
                        break
                    dst.write(buf)
                    written += len(buf)
            if written == 0:
                part_path.unlink(missing_ok=True)
                break
            parts.append(part_path)
            print(f"  created split part: {part_path.name} ({written / (1024 * 1024):.2f} MB)", flush=True)
            idx += 1

    # Write helper script for Windows end users to recombine & extract cleanly
    helper_ps1 = zip_path.parent / "extract_portable.ps1"
    helper_ps1.write_text(
        f"""$ErrorActionPreference = "Stop"
$OutZip = "{zip_path.name}"
$Parts = Get-ChildItem "$OutZip.*" | Where-Object {{ $_.Name -match '\\.\\d{{3}}$' }} | Sort-Object Name
if (-not $Parts) {{ throw "Split archive parts ($OutZip.001, ...) not found in current folder." }}
Write-Host "Reassembling $OutZip from $($Parts.Count) parts..."
$outStream = [System.IO.File]::Create((Join-Path (Get-Location) $OutZip))
try {{
    foreach ($p in $Parts) {{
        Write-Host "  appending $($p.Name)..."
        $inStream = [System.IO.File]::OpenRead($p.FullName)
        try {{ $inStream.CopyTo($outStream) }} finally {{ $inStream.Dispose() }}
    }}
}} finally {{
    $outStream.Dispose()
}}
Write-Host "Extracting $OutZip ..."
Expand-Archive -Path $OutZip -DestinationPath "." -Force
Write-Host "Done! Run .\\LocalAISemanticSearchStudio\\LocalAISemanticSearchStudio.exe"
""",
        encoding="utf-8",
    )
    return parts


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    portable_dir = root / "portable_dist" / "LocalAISemanticSearchStudio"
    zip_path = root / "portable_dist" / "LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip"
    if not portable_dir.exists():
        print(f"Missing portable dir: {portable_dir}", file=sys.stderr)
        return 1

    build_zip(portable_dir, zip_path)
    full_sha = sha256_file(zip_path)
    (zip_path.parent / f"{zip_path.name}.sha256").write_text(f"{full_sha}  {zip_path.name}\n", encoding="utf-8")

    artifacts = split_if_needed(zip_path)
    sums_lines = [f"{full_sha}  {zip_path.name}"]
    for art in artifacts:
        if art != zip_path:
            s = sha256_file(art)
            sums_lines.append(f"{s}  {art.name}")
    (zip_path.parent / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print("\n".join(sums_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
