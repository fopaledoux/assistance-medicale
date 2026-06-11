from dataclasses import dataclass
from pathlib import Path

from app.ingestion.cleaner import clean_text
from app.ingestion.text_extractor import ExtractedDocument


@dataclass(frozen=True)
class TextChunk:
    id: str
    text: str
    chunk_index: int
    source_start: int
    source_end: int
    page_number: int | None
    metadata: dict
    citation: dict


def chunk_extracted_document(
    document: ExtractedDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be greater or equal to 0 and below chunk_size")

    chunks: list[TextChunk] = []
    chunk_index = 0
    for section in document.sections:
        cleaned = clean_text(section.text)
        if not cleaned:
            continue

        for start, end, text in split_text(cleaned, chunk_size, chunk_overlap):
            chunk_index += 1
            citation = build_citation(
                filename=document.source.filename,
                storage_path=document.source.storage_path,
                page_number=section.page_number,
                chunk_index=chunk_index,
            )
            metadata = {
                "document_id": document.source.file_hash,
                "chunk_id": f"{document.source.file_hash}:{chunk_index:04d}",
                "title": Path(document.source.filename).stem,
                "source": document.source.storage_path,
                "source_url": "",
                "page": section.page_number or 0,
                "section": "",
                "document_type": document.source.path.suffix.lower().lstrip("."),
                "source_filename": document.source.filename,
                "source_path": document.source.storage_path,
                "file_hash": document.source.file_hash,
                "file_size": document.source.file_size,
                "content_type": document.source.content_type,
                "page_number": section.page_number,
                "chunk_index": chunk_index,
                "source_start": start,
                "source_end": end,
            }
            chunks.append(
                TextChunk(
                    id=f"{document.source.file_hash}:{chunk_index:04d}",
                    text=text,
                    chunk_index=chunk_index,
                    source_start=start,
                    source_end=end,
                    page_number=section.page_number,
                    metadata=metadata,
                    citation=citation,
                )
            )

    return chunks


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int, str]]:
    chunks: list[tuple[int, int, str]] = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            boundary = text.rfind(" ", start, end)
            if boundary > start + int(chunk_size * 0.5):
                end = boundary

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append((start, end, chunk_text))

        if end >= text_length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def build_citation(
    *,
    filename: str,
    storage_path: str,
    page_number: int | None,
    chunk_index: int,
) -> dict:
    label = f"{filename}, chunk {chunk_index}"
    if page_number is not None:
        label = f"{filename}, page {page_number}, chunk {chunk_index}"
    return {
        "label": label,
        "source_path": storage_path,
        "page_number": page_number,
        "chunk_index": chunk_index,
    }
