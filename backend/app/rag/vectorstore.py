from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from app.core.config import settings
from app.rag.embeddings import get_embedding_model


logger = logging.getLogger(__name__)

CHROMA_METADATA_FIELDS = (
    "document_id",
    "chunk_id",
    "title",
    "source",
    "source_url",
    "page",
    "section",
    "document_type",
)


@dataclass(frozen=True)
class IndexingSummary:
    collection_name: str
    persist_dir: Path
    indexed_chunks: int


@dataclass(frozen=True)
class VectorSearchResult:
    id: str
    text: str
    similarity: float
    metadata: dict[str, Any]
    citation: dict[str, Any]


class ChromaVectorStore:
    def __init__(
        self,
        *,
        persist_dir: str | Path = settings.CHROMA_DB_PATH,
        collection_name: str = settings.CHROMA_COLLECTION_NAME,
        embedding_model: Embeddings | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model or get_embedding_model()
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.vectorstore = self._create_vectorstore()

    def _create_vectorstore(self) -> Chroma:
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_model,
            collection_metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model.info.name,
                "embedding_dimensions": self.embedding_model.info.dimensions,
            },
        )

    def reset_collection(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except ValueError:
            pass
        self.vectorstore = self._create_vectorstore()

    def index_chunks_from_jsonl(
        self,
        chunks_path: str | Path,
        *,
        reset: bool = True,
        batch_size: int = 100,
    ) -> IndexingSummary:
        records = read_jsonl(Path(chunks_path))
        if reset:
            self.reset_collection()

        return self.upsert_chunk_records(records, batch_size=batch_size)

    def upsert_chunk_records(
        self,
        records: list[dict[str, Any]],
        *,
        batch_size: int = 100,
    ) -> IndexingSummary:
        records_to_index = deduplicate_chunk_records(records)
        for start in range(0, len(records_to_index), batch_size):
            batch = records_to_index[start : start + batch_size]
            self.vectorstore.add_texts(
                texts=[record["text"] for record in batch],
                ids=[record["id"] for record in batch],
                metadatas=[metadata_for_chroma(record) for record in batch],
            )

        return IndexingSummary(
            collection_name=self.collection_name,
            persist_dir=self.persist_dir,
            indexed_chunks=len(records_to_index),
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_similarity: float = settings.RAG_MIN_SIMILARITY,
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            return []

        search_results: list[VectorSearchResult] = []
        for document, distance in self.vectorstore.similarity_search_with_score(
            query,
            k=top_k,
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            if similarity < min_similarity:
                continue
            metadata = dict(document.metadata or {})
            chunk_id = str(metadata.get("chunk_id") or document.id or "")
            search_results.append(
                VectorSearchResult(
                    id=chunk_id,
                    text=document.page_content,
                    similarity=similarity,
                    metadata=metadata,
                    citation=citation_from_metadata(metadata),
                )
            )
        return search_results


def metadata_for_chroma(record: dict[str, Any]) -> dict[str, str | int | float | bool]:
    source_metadata = record.get("metadata", {})
    metadata: dict[str, str | int | float | bool] = {}
    for field in CHROMA_METADATA_FIELDS:
        value = source_metadata.get(field)
        metadata[field] = normalize_metadata_value(value)

    metadata["file_hash"] = normalize_metadata_value(source_metadata.get("file_hash"))
    metadata["content_type"] = normalize_metadata_value(
        source_metadata.get("content_type")
    )
    metadata["source_filename"] = normalize_metadata_value(
        source_metadata.get("source_filename")
    )
    metadata["citation_label"] = normalize_metadata_value(
        record.get("citation", {}).get("label")
    )
    return metadata


def deduplicate_chunk_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduplicated: dict[str, dict[str, Any]] = {}
    skipped = 0
    duplicates = 0

    for record in records:
        chunk_id = record.get("id")
        text = record.get("text")
        if not isinstance(chunk_id, str) or not chunk_id:
            skipped += 1
            continue
        if not isinstance(text, str) or not text.strip():
            skipped += 1
            continue
        if chunk_id in deduplicated:
            duplicates += 1
        deduplicated[chunk_id] = record

    if skipped:
        logger.warning("Skipped %s invalid chunk record(s) before Chroma upsert.", skipped)
    if duplicates:
        logger.warning("Deduplicated %s duplicate chunk id(s) before Chroma upsert.", duplicates)

    return list(deduplicated.values())


def normalize_metadata_value(value: Any) -> str | int | float | bool:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def citation_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": metadata.get("citation_label") or metadata.get("title") or "",
        "source_path": metadata.get("source") or "",
        "source_url": metadata.get("source_url") or "",
        "page_number": metadata.get("page") or 0,
        "chunk_id": metadata.get("chunk_id") or "",
    }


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


def default_chunks_path() -> Path:
    return Path(settings.CHUNKS_PATH)


def index_processed_chunks(
    *,
    chunks_path: str | Path | None = None,
    reset: bool = True,
) -> IndexingSummary:
    store = ChromaVectorStore()
    return store.index_chunks_from_jsonl(chunks_path or default_chunks_path(), reset=reset)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indexation Chroma des chunks locaux.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("--chunks-path", default=str(default_chunks_path()))
    index_parser.add_argument("--no-reset", action="store_true")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--min-similarity", type=float, default=settings.RAG_MIN_SIMILARITY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "index":
        summary = index_processed_chunks(
            chunks_path=args.chunks_path,
            reset=not args.no_reset,
        )
        print(
            json.dumps(
                {
                    "collection_name": summary.collection_name,
                    "persist_dir": str(summary.persist_dir),
                    "indexed_chunks": summary.indexed_chunks,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "search":
        store = ChromaVectorStore()
        results = store.search(
            args.query,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
        )
        print(
            json.dumps(
                [
                    {
                        "id": result.id,
                        "similarity": result.similarity,
                        "metadata": result.metadata,
                        "citation": result.citation,
                        "text": result.text,
                    }
                    for result in results
                ],
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
