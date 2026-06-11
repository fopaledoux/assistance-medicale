from __future__ import annotations

from datetime import UTC, datetime
import json
import logging
from pathlib import Path
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.core.config import settings
from app.documents.models import Document
from app.documents.service import (
    DOCUMENT_STATUS_INDEXED,
    DOCUMENT_STATUS_INGESTION_FAILED,
    DOCUMENT_STATUS_PENDING_INGESTION,
)
from app.ingestion.chunker import chunk_extracted_document
from app.ingestion.loaders import RawDocument
from app.ingestion.pipeline import build_manifest_row, chunk_to_record, write_jsonl
from app.ingestion.text_extractor import extract_document_text
from app.rag.vectorstore import ChromaVectorStore


logger = logging.getLogger(__name__)


def process_documents_after_upload(db: Session, documents: list[Document]) -> None:
    candidate_documents = unique_documents(documents)
    documents_to_process = [
        document
        for document in candidate_documents
        if document.status != DOCUMENT_STATUS_INDEXED
    ]
    if not documents_to_process:
        return

    for document in documents_to_process:
        document.status = DOCUMENT_STATUS_PENDING_INGESTION
    db.commit()

    chunk_records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    indexed_documents: list[Document] = []
    failed_documents: list[Document] = []
    ingested_at = datetime.now(UTC).isoformat()

    for document in documents_to_process:
        try:
            raw_document = raw_document_from_document(document)
            extracted_document = extract_document_text(raw_document)
            chunks = chunk_extracted_document(
                extracted_document,
                chunk_size=settings.INGESTION_CHUNK_SIZE,
                chunk_overlap=settings.INGESTION_CHUNK_OVERLAP,
            )
            manifest_rows.append(
                build_manifest_row(
                    raw_document=raw_document,
                    chunks=chunks,
                    ingested_at=ingested_at,
                )
            )
            if not chunks:
                failed_documents.append(document)
                continue

            chunk_records.extend(chunk_to_record(chunk) for chunk in chunks)
            indexed_documents.append(document)
        except Exception:
            logger.exception(
                "Document ingestion failed after upload: document_id=%s",
                document.id,
            )
            failed_documents.append(document)

    try:
        if manifest_rows:
            merge_jsonl_by_file_hash(
                Path(settings.INGESTION_MANIFEST_PATH),
                manifest_rows,
                file_hash_from_manifest_row,
            )
        if chunk_records:
            merge_jsonl_by_file_hash(
                Path(settings.CHUNKS_PATH),
                chunk_records,
                file_hash_from_chunk_record,
            )
            indexing_summary = ChromaVectorStore().upsert_chunk_records(chunk_records)
            logger.info(
                "Document workflow indexed %s chunks in Chroma collection %s",
                indexing_summary.indexed_chunks,
                indexing_summary.collection_name,
            )

        for document in indexed_documents:
            document.status = DOCUMENT_STATUS_INDEXED
        for document in failed_documents:
            document.status = DOCUMENT_STATUS_INGESTION_FAILED
    except Exception:
        logger.exception("Document indexing failed after upload")
        for document in documents_to_process:
            document.status = DOCUMENT_STATUS_INGESTION_FAILED
    finally:
        db.commit()
        for document in documents_to_process:
            db.refresh(document)


def raw_document_from_document(document: Document) -> RawDocument:
    path = Path(document.storage_path)
    if not path.is_absolute():
        path = Path(settings.STORAGE_LOCAL_ROOT) / path

    if not path.exists():
        raise FileNotFoundError(f"Stored document not found: {path}")

    return RawDocument(
        path=path,
        filename=document.filename,
        storage_path=document.storage_path,
        file_hash=document.file_hash,
        file_size=document.file_size,
        content_type=document.content_type,
    )


def merge_jsonl_by_file_hash(
    path: Path,
    new_rows: list[dict[str, Any]],
    file_hash_getter: Callable[[dict[str, Any]], str],
) -> None:
    if not new_rows:
        return

    new_hashes = {file_hash_getter(row) for row in new_rows}
    existing_rows = [
        row
        for row in read_jsonl(path)
        if file_hash_getter(row) not in new_hashes
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, existing_rows + new_rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(
                    "Ignoring invalid JSONL row in %s at line %s",
                    path,
                    line_number,
                )
    return rows


def file_hash_from_manifest_row(row: dict[str, Any]) -> str:
    return str(row.get("file_hash") or "")


def file_hash_from_chunk_record(row: dict[str, Any]) -> str:
    return str(row.get("metadata", {}).get("file_hash") or "")


def unique_documents(documents: list[Document]) -> list[Document]:
    seen: set[int] = set()
    unique: list[Document] = []
    for document in documents:
        if document.id not in seen:
            seen.add(document.id)
            unique.append(document)
    return unique
