from pathlib import Path
import os

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.auth.service import get_current_active_user, get_current_admin_user
from app.core.config import settings
from app.db.session import get_db
from app.documents.schemas import (
    DocumentBatchUploadResponse,
    DocumentRead,
    DocumentUploadResponse,
)
from app.documents.service import list_documents_for_user, upload_document, upload_documents
from app.documents.workflow import process_documents_after_upload
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.users.models import User


router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("", response_model=list[DocumentRead])
def list_documents(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> list:
    return list_documents_for_user(db, owner_id=current_user.id)


@router.get("/debug")
def documents_debug(
    current_user: User = Depends(get_current_active_user),
) -> dict:
    raw_path = Path(settings.RAW_DOCUMENTS_PATH)
    raw_path.mkdir(parents=True, exist_ok=True)
    processed_path = Path(settings.PROCESSED_DOCUMENTS_PATH)
    processed_path.mkdir(parents=True, exist_ok=True)
    raw_files = [
        path
        for path in sorted(raw_path.rglob("*"))
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return {
        "current_working_directory": os.getcwd(),
        "raw_documents_path": str(raw_path),
        "raw_documents_path_exists": raw_path.exists(),
        "raw_documents_count": len(raw_files),
        "raw_documents_preview": [str(path) for path in raw_files[:10]],
        "processed_documents_path": str(processed_path),
        "chunks_path": settings.CHUNKS_PATH,
        "manifest_path": settings.INGESTION_MANIFEST_PATH,
        "chroma_db_path": settings.CHROMA_DB_PATH,
    }


@router.post("/upload", response_model=DocumentUploadResponse)
def upload_document_route(
    response: Response,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    result = upload_document(db, current_user=current_user, upload=file)
    if settings.DOCUMENT_AUTO_PROCESSING_ENABLED:
        process_documents_after_upload(db, [result.document])
    response.status_code = (
        status.HTTP_201_CREATED if result.created else status.HTTP_200_OK
    )
    return DocumentUploadResponse(document=result.document, created=result.created)


@router.post("/upload/batch", response_model=DocumentBatchUploadResponse)
def upload_documents_route(
    response: Response,
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
) -> DocumentBatchUploadResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Au moins un fichier est requis",
        )

    results = upload_documents(db, current_user=current_user, uploads=files)
    if settings.DOCUMENT_AUTO_PROCESSING_ENABLED:
        process_documents_after_upload(
            db,
            [result.document for result in results],
        )
    created_count = sum(1 for result in results if result.created)
    reused_count = len(results) - created_count
    response.status_code = (
        status.HTTP_201_CREATED if created_count > 0 else status.HTTP_200_OK
    )
    return DocumentBatchUploadResponse(
        documents=[
            DocumentUploadResponse(document=result.document, created=result.created)
            for result in results
        ],
        total=len(results),
        created_count=created_count,
        reused_count=reused_count,
    )
