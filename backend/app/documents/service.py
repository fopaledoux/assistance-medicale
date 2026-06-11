from dataclasses import dataclass

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.documents.models import Document
from app.storage.service import StorageService, get_storage_service
from app.users.models import User


DOCUMENT_STATUS_PENDING_INGESTION = "pending_ingestion"
DOCUMENT_STATUS_INDEXED = "indexed"
DOCUMENT_STATUS_INGESTION_FAILED = "ingestion_failed"


@dataclass(frozen=True)
class DocumentUploadResult:
    document: Document
    created: bool


def get_document_by_owner_and_hash(
    db: Session, *, owner_id: int, file_hash: str
) -> Document | None:
    return db.scalar(
        select(Document).where(
            Document.owner_id == owner_id,
            Document.file_hash == file_hash,
        )
    )


def list_documents_for_user(db: Session, *, owner_id: int) -> list[Document]:
    return list(
        db.scalars(
            select(Document)
            .where(Document.owner_id == owner_id)
            .order_by(Document.created_at.desc(), Document.id.desc())
        )
    )


def upload_document(
    db: Session,
    *,
    current_user: User,
    upload: UploadFile,
    storage: StorageService | None = None,
) -> DocumentUploadResult:
    storage = storage or get_storage_service()
    stored_file = storage.save_upload(
        file=upload.file,
        filename=upload.filename or "document",
        content_type=upload.content_type,
    )

    existing_document = get_document_by_owner_and_hash(
        db,
        owner_id=current_user.id,
        file_hash=stored_file.file_hash,
    )
    if existing_document is not None:
        return DocumentUploadResult(document=existing_document, created=False)

    document = Document(
        owner_id=current_user.id,
        filename=stored_file.filename,
        storage_path=stored_file.storage_path,
        storage_backend=stored_file.storage_backend,
        file_hash=stored_file.file_hash,
        file_size=stored_file.file_size,
        content_type=stored_file.content_type,
        status=DOCUMENT_STATUS_PENDING_INGESTION,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return DocumentUploadResult(document=document, created=True)


def upload_documents(
    db: Session,
    *,
    current_user: User,
    uploads: list[UploadFile],
    storage: StorageService | None = None,
) -> list[DocumentUploadResult]:
    storage = storage or get_storage_service()
    return [
        upload_document(db, current_user=current_user, upload=upload, storage=storage)
        for upload in uploads
    ]
