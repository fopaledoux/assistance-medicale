import json
from pathlib import Path
from uuid import uuid4

from app.rag.embeddings import LightweightHashingEmbeddings
from app.rag.vectorstore import ChromaVectorStore


def write_chunks(path: Path) -> None:
    rows = [
        {
            "id": "doc-aspirine:0001",
            "text": "L aspirine peut aider certaines douleurs selon le contexte medical.",
            "metadata": {
                "document_id": "doc-aspirine",
                "chunk_id": "doc-aspirine:0001",
                "title": "Notice aspirine",
                "source": "raw/aspirine.txt",
                "source_url": "",
                "page": 0,
                "section": "posologie",
                "document_type": "txt",
                "file_hash": "doc-aspirine",
                "source_filename": "aspirine.txt",
                "content_type": "text/plain",
            },
            "citation": {
                "label": "aspirine.txt, chunk 1",
                "source_path": "raw/aspirine.txt",
                "page_number": 0,
                "chunk_index": 1,
            },
        },
        {
            "id": "doc-hydratation:0001",
            "text": "Boire de l eau aide a maintenir une hydratation correcte.",
            "metadata": {
                "document_id": "doc-hydratation",
                "chunk_id": "doc-hydratation:0001",
                "title": "Hydratation",
                "source": "raw/hydratation.html",
                "source_url": "",
                "page": 0,
                "section": "",
                "document_type": "html",
                "file_hash": "doc-hydratation",
                "source_filename": "hydratation.html",
                "content_type": "text/html",
            },
            "citation": {
                "label": "hydratation.html, chunk 1",
                "source_path": "raw/hydratation.html",
                "page_number": 0,
                "chunk_index": 1,
            },
        },
    ]
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row))
            output.write("\n")


def test_chroma_indexes_chunks_and_searches_with_metadata(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    write_chunks(chunks_path)
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name=f"test_{uuid4().hex}",
        embedding_model=LightweightHashingEmbeddings(dimensions=64),
    )

    summary = store.index_chunks_from_jsonl(chunks_path)
    results = store.search("douleur aspirine", top_k=2, min_similarity=0.0)

    assert summary.indexed_chunks == 2
    assert results
    assert results[0].metadata["document_id"] == "doc-aspirine"
    assert results[0].metadata["chunk_id"] == "doc-aspirine:0001"
    assert results[0].metadata["title"] == "Notice aspirine"
    assert results[0].metadata["source"] == "raw/aspirine.txt"
    assert results[0].metadata["source_url"] == ""
    assert results[0].metadata["page"] == 0
    assert results[0].metadata["section"] == "posologie"
    assert results[0].metadata["document_type"] == "txt"
    assert results[0].citation["source_path"] == "raw/aspirine.txt"


def test_min_similarity_filters_results(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    write_chunks(chunks_path)
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name=f"test_{uuid4().hex}",
        embedding_model=LightweightHashingEmbeddings(dimensions=64),
    )

    store.index_chunks_from_jsonl(chunks_path)

    assert store.search("douleur aspirine", top_k=2, min_similarity=1.1) == []
