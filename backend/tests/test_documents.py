import json
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.chat import models as chat_models  # noqa: F401
from app.core.config import settings
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.documents import models as document_models  # noqa: F401
from app.documents.models import Document
from app.documents.service import DOCUMENT_STATUS_INDEXED, DOCUMENT_STATUS_PENDING_INGESTION
from app.documents.workflow import process_documents_after_upload
from app.main import app
from app.rag.vectorstore import ChromaVectorStore
from app.users import models as user_models  # noqa: F401
from app.users.models import User


client = TestClient(app)
alembic_config = Config("alembic.ini")


@pytest.fixture(autouse=True)
def reset_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = tmp_path / "data"
    monkeypatch.setattr(settings, "STORAGE_LOCAL_ROOT", str(data_root))
    monkeypatch.setattr(settings, "RAW_DOCUMENTS_PATH", str(data_root / "raw"))
    monkeypatch.setattr(settings, "UPLOAD_DOCUMENTS_PATH", str(data_root / "raw"))
    monkeypatch.setattr(settings, "PROCESSED_DOCUMENTS_PATH", str(data_root / "processed"))
    monkeypatch.setattr(settings, "CHUNKS_PATH", str(data_root / "processed" / "chunks.jsonl"))
    monkeypatch.setattr(
        settings,
        "INGESTION_MANIFEST_PATH",
        str(data_root / "processed" / "ingestion_manifest.jsonl"),
    )
    monkeypatch.setattr(settings, "CHROMA_DB_PATH", str(data_root / "chroma"))
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", str(data_root / "chroma"))
    monkeypatch.setattr(settings, "CHROMA_COLLECTION_NAME", f"test_documents_{uuid4().hex}")
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "hashing-mvp-384")
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 384)
    monkeypatch.setattr(settings, "DOCUMENT_AUTO_PROCESSING_ENABLED", False)

    Base.metadata.drop_all(bind=engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    command.upgrade(alembic_config, "head")


def auth_headers(
    email: str = "doc.owner@example.com", *, is_superuser: bool = False
) -> dict[str, str]:
    password = "secret-medical"
    client.post(
        "/auth/register",
        json={"email": email, "password": password, "full_name": "Doc Owner"},
    )
    if is_superuser:
        with SessionLocal() as db:
            user = db.scalar(select(User).where(User.email == email.lower()))
            assert user is not None
            user.is_superuser = True
            db.commit()

    response = client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_upload_requires_authentication() -> None:
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"contenu medical", "text/plain")},
    )

    assert response.status_code == 401


def test_upload_requires_admin_user() -> None:
    response = client.post(
        "/documents/upload",
        headers=auth_headers("regular-doc-user@example.com"),
        files={"file": ("notes.txt", b"contenu medical", "text/plain")},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Droits administrateur requis"


def test_batch_upload_requires_admin_user() -> None:
    response = client.post(
        "/documents/upload/batch",
        headers=auth_headers("regular-batch-user@example.com"),
        files=[
            ("files", ("one.txt", b"premier contenu", "text/plain")),
            ("files", ("two.txt", b"deuxieme contenu", "text/plain")),
        ],
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Droits administrateur requis"


def test_upload_stores_file_locally_and_metadata_in_postgres() -> None:
    headers = auth_headers(is_superuser=True)

    response = client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("notes patient.txt", b"contenu medical", "text/plain")},
    )

    assert response.status_code == 201
    payload = response.json()
    document = payload["document"]

    assert payload["created"] is True
    assert document["filename"] == "notes_patient.txt"
    assert document["storage_backend"] == "local"
    assert document["content_type"] == "text/plain"
    assert document["file_size"] == len(b"contenu medical")
    assert len(document["file_hash"]) == 64
    assert document["storage_path"].startswith("raw/")
    assert document["status"] == DOCUMENT_STATUS_PENDING_INGESTION

    stored_path = Path(settings.STORAGE_LOCAL_ROOT) / document["storage_path"]
    assert stored_path.exists()
    assert stored_path.read_bytes() == b"contenu medical"

    list_response = client.get("/documents", headers=headers)
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1


def test_batch_upload_stores_multiple_files() -> None:
    headers = auth_headers("batch-doc@example.com", is_superuser=True)

    response = client.post(
        "/documents/upload/batch",
        headers=headers,
        files=[
            ("files", ("one.txt", b"premier contenu", "text/plain")),
            ("files", ("two.txt", b"deuxieme contenu", "text/plain")),
        ],
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["total"] == 2
    assert payload["created_count"] == 2
    assert payload["reused_count"] == 0
    assert [item["created"] for item in payload["documents"]] == [True, True]
    assert {item["document"]["status"] for item in payload["documents"]} == {
        DOCUMENT_STATUS_PENDING_INGESTION
    }
    assert {item["document"]["filename"] for item in payload["documents"]} == {
        "one.txt",
        "two.txt",
    }

    list_response = client.get("/documents", headers=headers)
    assert list_response.status_code == 200
    assert len(list_response.json()) == 2


def test_document_workflow_marks_pending_document_as_indexed() -> None:
    headers = auth_headers("workflow-doc@example.com", is_superuser=True)
    upload_response = client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("workflow.txt", b"contenu workflow medical", "text/plain")},
    )
    document_id = upload_response.json()["document"]["id"]

    with SessionLocal() as db:
        document = db.get(Document, document_id)
        assert document is not None
        process_documents_after_upload(db, [document])
        assert document.status == DOCUMENT_STATUS_INDEXED

    chunks_path = Path(settings.CHUNKS_PATH)
    manifest_path = Path(settings.INGESTION_MANIFEST_PATH)
    assert chunks_path.exists()
    assert manifest_path.exists()

    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert chunks[0]["text"] == "contenu workflow medical"
    assert chunks[0]["metadata"]["source"].startswith("raw/")

    results = ChromaVectorStore().search(
        "workflow medical",
        top_k=1,
        min_similarity=0.0,
    )
    assert results
    assert results[0].metadata["source"].startswith("raw/")


def test_duplicate_upload_reuses_existing_document_metadata() -> None:
    headers = auth_headers("duplicate-doc@example.com", is_superuser=True)
    files = {"file": ("same.txt", b"meme contenu", "text/plain")}

    first_response = client.post("/documents/upload", headers=headers, files=files)
    second_response = client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("renamed.txt", b"meme contenu", "text/plain")},
    )

    first_document = first_response.json()["document"]
    second_payload = second_response.json()
    second_document = second_payload["document"]

    assert first_response.status_code == 201
    assert second_response.status_code == 200
    assert second_payload["created"] is False
    assert second_document["id"] == first_document["id"]
    assert second_document["file_hash"] == first_document["file_hash"]

    list_response = client.get("/documents", headers=headers)
    assert len(list_response.json()) == 1
