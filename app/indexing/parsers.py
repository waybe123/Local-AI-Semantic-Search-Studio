"""Image preprocessing, hashing, thumbnails, and document text extraction & chunking."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from app.config import get_thumbnails_dir


@dataclass
class ParsedImage:
    sha256: str
    phash: str
    dhash: str
    width: int
    height: int
    thumbnail_path: str


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int | None
    text: str


@dataclass
class ParsedDocument:
    sha256: str
    page_count: int
    chunks: list[TextChunk]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_and_thumbnail_image(
    path: Path,
    collection_id: str,
    file_id: str,
    thumb_size: int = 320,
) -> ParsedImage:
    """Validate image, extract resolution and perceptual hashes, and write local thumbnail."""
    sha = compute_sha256(path)
    with Image.open(path) as img:
        img.load()
        oriented = ImageOps.exif_transpose(img)
        width, height = oriented.size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid zero-dimension image.")
        rgb = oriented.convert("RGB")
        ph = str(imagehash.phash(rgb))
        dh = str(imagehash.dhash(rgb))

        thumb_dir = get_thumbnails_dir() / collection_id
        thumb_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = thumb_dir / f"{file_id}.jpg"
        thumb = rgb.copy()
        thumb.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        thumb.save(thumb_path, format="JPEG", quality=85, optimize=True)

    return ParsedImage(
        sha256=sha,
        phash=ph,
        dhash=dh,
        width=int(width),
        height=int(height),
        thumbnail_path=str(thumb_path),
    )


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    page_number: int | None = None,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping character/word-aware chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [TextChunk(chunk_index=start_index, page_number=page_number, text=cleaned)]

    chunks: list[TextChunk] = []
    step = max(50, chunk_size - chunk_overlap)
    pos = 0
    idx = start_index
    n = len(cleaned)
    while pos < n:
        end = min(n, pos + chunk_size)
        # Try breaking cleanly on whitespace near end
        if end < n:
            space = cleaned.rfind(" ", pos + step // 2, end)
            if space > pos:
                end = space
        piece = cleaned[pos:end].strip()
        if piece:
            chunks.append(TextChunk(chunk_index=idx, page_number=page_number, text=piece))
            idx += 1
        if end >= n:
            break
        pos = max(pos + 1, end - chunk_overlap)
    return chunks


def parse_document(
    path: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> ParsedDocument:
    """Extract text from TXT, Markdown, PDF, or DOCX and split into overlapping chunks."""
    sha = compute_sha256(path)
    ext = path.suffix.lower()
    all_chunks: list[TextChunk] = []
    page_count = 1

    if ext in {".txt", ".md", ".markdown"}:
        raw = path.read_text(encoding="utf-8", errors="replace")
        all_chunks = chunk_text(raw, chunk_size=chunk_size, chunk_overlap=chunk_overlap, page_number=1)
    elif ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        page_count = max(1, len(reader.pages))
        next_idx = 0
        for p_idx, page in enumerate(reader.pages, start=1):
            ptext = page.extract_text() or ""
            pchunks = chunk_text(
                ptext,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                page_number=p_idx,
                start_index=next_idx,
            )
            all_chunks.extend(pchunks)
            next_idx += len(pchunks)
    elif ext == ".docx":
        import docx

        doc = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        # Also collect table text if any
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    paragraphs.append(row_txt)
        joined = "\n".join(paragraphs)
        all_chunks = chunk_text(joined, chunk_size=chunk_size, chunk_overlap=chunk_overlap, page_number=1)
    else:
        raise ValueError(f"Unsupported document format: {ext}")

    return ParsedDocument(sha256=sha, page_count=page_count, chunks=all_chunks)
