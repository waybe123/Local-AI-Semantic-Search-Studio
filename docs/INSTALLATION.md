# Installation Guide

## Option 1: Windows x64 Portable Release (Recommended for End Users)

1. Download all release archive parts (`LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip.001`, `LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip.002`), `extract_portable.ps1`, and `SHA256SUMS.txt` from the GitHub Releases page into a writable folder (e.g., `D:\Apps\LocalAISemanticSearchStudio\`).
2. Verify checksums (`Get-FileHash`) and run `powershell -ExecutionPolicy Bypass -File .\extract_portable.ps1` to reassemble and extract the archive.
3. Double-click `LocalAISemanticSearchStudio\LocalAISemanticSearchStudio.exe`.
4. The studio starts a localhost backend (`http://127.0.0.1:8420`) and opens your browser automatically.
5. No manual Python, Node.js, or CUDA Toolkit installation is required. (An up-to-date NVIDIA GPU driver enables CUDA acceleration automatically; otherwise, the studio falls back cleanly to CPU.)

> **Note on Model Weights**: To keep the portable distribution lightweight and license-clean, embedding model weights are not bundled in the ZIP. Download models on demand from the **Model Library** tab (internet is needed only for that one-time weight download, or import local `.safetensors` directories offline).

## Option 2: Running from Source (Developers)

### Prerequisites
- Windows 10/11 x64
- Python 3.12+ (`uv` or `venv`)
- Node.js 20+ (only if rebuilding the React UI)

### Setup
```powershell
git clone https://github.com/waybe123/Local-AI-Semantic-Search-Studio.git
cd Local-AI-Semantic-Search-Studio
python -m venv .venv
.\.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

python -m app.launcher
```
