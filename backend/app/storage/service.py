from dataclasses import dataclass
from typing import BinaryIO, Protocol


@dataclass(frozen=True)
class StoredFile:
    filename: str
    storage_path: str
    storage_backend: str
    file_hash: str
    file_size: int
    content_type: str | None = None


class StorageService(Protocol):
    backend_name: str

    def save_upload(
        self,
        *,
        file: BinaryIO,
        filename: str,
        content_type: str | None = None,
    ) -> StoredFile:
        pass


def get_storage_service() -> StorageService:
    from app.core.config import settings

    if settings.STORAGE_BACKEND == "local":
        from app.storage.local_storage import LocalStorage

        return LocalStorage()

    if settings.STORAGE_BACKEND == "s3":
        from app.storage.s3_storage import S3Storage

        return S3Storage()

    raise RuntimeError(f"Unsupported storage backend: {settings.STORAGE_BACKEND}")
