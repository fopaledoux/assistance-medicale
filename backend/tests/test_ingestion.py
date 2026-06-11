import json
from pathlib import Path

from app.ingestion.cleaner import clean_text
from app.ingestion.pipeline import run_ingestion


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  Ligne  1\r\n\r\n\r\n Ligne\t2 \x00 ") == "Ligne 1\n\nLigne 2"


def test_local_ingestion_processes_txt_and_html_to_jsonl(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (tmp_path / "processed").mkdir()
    (raw_dir / "guide.txt").write_text(
        "Patient stable. Surveillance quotidienne recommandee. " * 8,
        encoding="utf-8",
    )
    (raw_dir / "page.html").write_text(
        """
        <html>
          <head><style>.hidden { color: red; }</style></head>
          <body><h1>Titre</h1><p>Texte visible pour ingestion.</p></body>
        </html>
        """,
        encoding="utf-8",
    )

    summary = run_ingestion(data_root=tmp_path, chunk_size=90, chunk_overlap=15)

    assert summary.raw_documents == 2
    assert summary.processed_documents == 2
    assert summary.chunks >= 3
    assert summary.chunks_path.exists()
    assert summary.manifest_path.exists()

    chunks = read_jsonl(summary.chunks_path)
    manifest = read_jsonl(summary.manifest_path)

    assert {row["source_filename"] for row in manifest} == {"guide.txt", "page.html"}
    assert all("text" in chunk for chunk in chunks)
    assert all("metadata" in chunk for chunk in chunks)
    assert all("citation" in chunk for chunk in chunks)
    assert chunks[0]["metadata"]["source_path"].startswith("raw/")
    assert chunks[0]["citation"]["label"]
    assert "hidden" not in " ".join(chunk["text"] for chunk in chunks)
