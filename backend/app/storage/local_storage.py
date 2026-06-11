from pathlib import Path
import hashlib
import logging
import re
import shutil
from typing import BinaryIO
from uuid import uuid4

from app.core.config import settings
from app.storage.service import StoredFile


SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
logger = logging.getLogger(__name__)


class LocalStorage:
    backend_name = "local"

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or settings.STORAGE_LOCAL_ROOT)
        self.raw_dir = Path(settings.RAW_DOCUMENTS_PATH)
        self.uploads_dir = Path(settings.UPLOAD_DOCUMENTS_PATH)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(
        self,
        *,
        file: BinaryIO,
        filename: str,
        content_type: str | None = None,
    ) -> StoredFile:
        safe_filename = self._sanitize_filename(filename)
        temp_path = self.uploads_dir / f".upload-{uuid4().hex}.tmp"
        digest = hashlib.sha256()
        file_size = 0

        with temp_path.open("wb") as output:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
                file_size += len(chunk)
                output.write(chunk)

        file_hash = digest.hexdigest()
        final_path = self._path_for_hash(
            base_dir=self.uploads_dir,
            file_hash=file_hash,
            filename=safe_filename,
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)

        if final_path.exists():
            temp_path.unlink()
        else:
            shutil.move(str(temp_path), final_path)

        logger.info(
            "Document upload stored: original=%s final=%s size=%s content_type=%s",
            filename,
            final_path,
            file_size,
            content_type,
        )

        return StoredFile(
            filename=safe_filename,
            storage_path=self._relative_storage_path(final_path),
            storage_backend=self.backend_name,
            file_hash=file_hash,
            file_size=file_size,
            content_type=content_type,
        )

    def save_raw_bytes(self, *, content: bytes, filename: str) -> StoredFile:
        safe_filename = self._sanitize_filename(filename)
        file_hash = hashlib.sha256(content).hexdigest()
        final_path = self._path_for_hash(
            base_dir=self.raw_dir,
            file_hash=file_hash,
            filename=safe_filename,
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)

        if not final_path.exists():
            final_path.write_bytes(content)

        logger.info(
            "Raw document stored: filename=%s final=%s size=%s",
            filename,
            final_path,
            len(content),
        )

        return StoredFile(
            filename=safe_filename,
            storage_path=self._relative_storage_path(final_path),
            storage_backend=self.backend_name,
            file_hash=file_hash,
            file_size=len(content),
        )

    def _path_for_hash(self, *, base_dir: Path, file_hash: str, filename: str) -> Path:
        return base_dir / file_hash[:2] / f"{file_hash}_{filename}"

    def _relative_storage_path(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    def _sanitize_filename(self, filename: str) -> str:
        name = Path(filename).name.strip() or "document"
        sanitized = SAFE_FILENAME_PATTERN.sub("_", name)
        return sanitized[:255] or "document"
