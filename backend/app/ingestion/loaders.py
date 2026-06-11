from dataclasses import dataclass
from pathlib import Path
import hashlib
import mimetypes


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".html", ".htm", ".xml", ".md"}


@dataclass(frozen=True)
class RawDocument:
    path: Path
    filename: str
    storage_path: str
    file_hash: str
    file_size: int
    content_type: str | None


def iter_raw_documents(raw_dir: str | Path, *, data_root: str | Path) -> list[RawDocument]:
    raw_path = Path(raw_dir)
    root_path = Path(data_root)
    raw_path.mkdir(parents=True, exist_ok=True)

    documents: list[RawDocument] = []
    for path in sorted(raw_path.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        documents.append(
            RawDocument(
                path=path,
                filename=path.name,
                storage_path=relative_storage_path(path, root_path),
                file_hash=compute_file_hash(path),
                file_size=path.stat().st_size,
                content_type=mimetypes.guess_type(path.name)[0],
            )
        )
    return documents


def relative_storage_path(path: Path, root_path: Path) -> str:
    try:
        return path.relative_to(root_path).as_posix()
    except ValueError:
        return path.as_posix()


def compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
