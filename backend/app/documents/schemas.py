from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentRead(BaseModel):
    id: int
    owner_id: int
    filename: str
    storage_path: str
    storage_backend: str
    file_hash: str
    file_size: int
    content_type: str | None = None
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentUploadResponse(BaseModel):
    document: DocumentRead
    created: bool


class DocumentBatchUploadResponse(BaseModel):
    documents: list[DocumentUploadResponse]
    total: int
    created_count: int
    reused_count: int
