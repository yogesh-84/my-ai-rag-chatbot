"""Validate uploads and retain source/page metadata without saving raw files."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePath

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BATCH_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_PAGES = 200
MAX_CHUNKS = 1500

@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    page: int | None
    text: str

def split_text(text: str, size: int = 1000, overlap: int = 160):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk size or overlap.")
    text = text.strip()
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary != -1:
                end = boundary
        part = text[start:end].strip()
        if part:
            yield part
        if end == len(text):
            break
        start = max(start + 1, end - overlap)

def extract_chunks(filename: str, content: bytes) -> list[Chunk]:
    filename = PurePath(filename.replace("\\", "/")).name
    suffix = PurePath(filename).suffix.lower()
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("Each document must contain data and be at most 10 MB.")
    if suffix == ".txt":
        try:
            pages = [(None, content.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must use UTF-8 encoding.") from exc
    elif suffix == ".pdf":
        from pypdf import PdfReader
        if not content.startswith(b"%PDF-"):
            raise ValueError("File does not have a valid PDF header.")
        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")
            if len(reader.pages) > MAX_PAGES:
                raise ValueError(f"PDFs may contain at most {MAX_PAGES} pages.")
            pages, total = [], 0
            for i, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > MAX_TEXT_CHARS:
                    raise ValueError("Extracted text exceeds the document limit.")
                pages.append((i, text))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Unable to read this PDF.") from exc
    else:
        raise ValueError("Only PDF and UTF-8 TXT files are supported.")
    if sum(len(text) for _, text in pages) > MAX_TEXT_CHARS:
        raise ValueError("Extracted text exceeds the document limit.")
    doc_id = sha256(content).hexdigest()
    chunks = [
        Chunk(f"{doc_id}:{page or 0}:{i}", doc_id, filename, page, part)
        for page, text in pages
        for i, part in enumerate(split_text(text))
    ]
    if not chunks:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Document contains too many chunks; split it into smaller files.")
    return chunks
