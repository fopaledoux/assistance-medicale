from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
from pathlib import Path

from app.core.config import settings
from app.ingestion.chunker import TextChunk, chunk_extracted_document
from app.ingestion.loaders import RawDocument, iter_raw_documents
from app.ingestion.text_extractor import extract_document_text


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionSummary:
    raw_documents: int
    processed_documents: int
    chunks: int
    chunks_path: Path
    manifest_path: Path


def run_ingestion(
    *,
    data_root: str | Path = settings.STORAGE_LOCAL_ROOT,
    chunk_size: int = settings.INGESTION_CHUNK_SIZE,
    chunk_overlap: int = settings.INGESTION_CHUNK_OVERLAP,
) -> IngestionSummary:
    root = Path(data_root)
    uses_configured_root = root == Path(settings.STORAGE_LOCAL_ROOT)
    raw_dir = Path(settings.RAW_DOCUMENTS_PATH) if uses_configured_root else root / "raw"
    processed_dir = (
        Path(settings.PROCESSED_DOCUMENTS_PATH)
        if uses_configured_root
        else root / "processed"
    )
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_documents = iter_raw_documents(raw_dir, data_root=root)
    logger.info("RAW_DOCUMENTS_PATH=%s", raw_dir)
    logger.info("Detected raw documents: %s", len(raw_documents))
    logger.info(
        "First raw documents: %s",
        [str(document.path) for document in raw_documents[:10]],
    )
    all_chunks: list[TextChunk] = []
    manifest_rows: list[dict] = []
    ingested_at = datetime.now(UTC).isoformat()

    for raw_document in raw_documents:
        extracted_document = extract_document_text(raw_document)
        chunks = chunk_extracted_document(
            extracted_document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)
        manifest_rows.append(
            build_manifest_row(
                raw_document=raw_document,
                chunks=chunks,
                ingested_at=ingested_at,
            )
        )

    chunks_path = (
        Path(settings.CHUNKS_PATH) if uses_configured_root else processed_dir / "chunks.jsonl"
    )
    manifest_path = (
        Path(settings.INGESTION_MANIFEST_PATH)
        if uses_configured_root
        else processed_dir / "ingestion_manifest.jsonl"
    )
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(chunks_path, [chunk_to_record(chunk) for chunk in all_chunks])
    write_jsonl(manifest_path, manifest_rows)
    logger.info("Processed documents: %s", len(manifest_rows))
    logger.info("Created chunks: %s", len(all_chunks))

    return IngestionSummary(
        raw_documents=len(raw_documents),
        processed_documents=len(manifest_rows),
        chunks=len(all_chunks),
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )


def build_manifest_row(
    *,
    raw_document: RawDocument,
    chunks: list[TextChunk],
    ingested_at: str,
) -> dict:
    return {
        "source_filename": raw_document.filename,
        "source_path": raw_document.storage_path,
        "file_hash": raw_document.file_hash,
        "file_size": raw_document.file_size,
        "content_type": raw_document.content_type,
        "chunk_count": len(chunks),
        "chunk_ids": [chunk.id for chunk in chunks],
        "ingested_at": ingested_at,
    }


def chunk_to_record(chunk: TextChunk) -> dict:
    return {
        "id": chunk.id,
        "text": chunk.text,
        "metadata": chunk.metadata,
        "citation": chunk.citation,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            output.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingestion locale des documents raw.")
    parser.add_argument("--data-root", default=settings.STORAGE_LOCAL_ROOT)
    parser.add_argument("--chunk-size", type=int, default=settings.INGESTION_CHUNK_SIZE)
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=settings.INGESTION_CHUNK_OVERLAP,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_ingestion(
        data_root=args.data_root,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(
        json.dumps(
            {
                "raw_documents": summary.raw_documents,
                "processed_documents": summary.processed_documents,
                "chunks": summary.chunks,
                "chunks_path": str(summary.chunks_path),
                "manifest_path": str(summary.manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
