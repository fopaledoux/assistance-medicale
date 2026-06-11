from typing import BinaryIO

from app.core.config import settings
from app.storage.service import StoredFile


class S3Storage:
    backend_name = "s3"

    def __init__(self) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "S3Storage requires boto3. Install it before enabling STORAGE_BACKEND=s3."
            ) from exc

        if not settings.S3_ENDPOINT_URL:
            raise RuntimeError("S3_ENDPOINT_URL is required for S3Storage.")
        if not settings.S3_ACCESS_KEY_ID or not settings.S3_SECRET_ACCESS_KEY:
            raise RuntimeError("S3 credentials are required for S3Storage.")

        self.bucket_name = settings.S3_BUCKET_NAME
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.S3_ACCESS_KEY_ID,
            aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY,
            region_name=settings.S3_REGION_NAME,
        )

    def save_upload(
        self,
        *,
        file: BinaryIO,
        filename: str,
        content_type: str | None = None,
    ) -> StoredFile:
        raise NotImplementedError(
            "S3Storage is prepared for MinIO but not enabled in the MVP upload flow."
        )
