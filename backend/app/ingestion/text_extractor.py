from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from app.ingestion.loaders import RawDocument


@dataclass(frozen=True)
class ExtractedSection:
    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    source: RawDocument
    sections: list[ExtractedSection]


class HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        if tag in {"p", "br", "li", "div", "section", "article", "h1", "h2", "h3"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "li", "div", "section", "article"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(self._parts)


def extract_document_text(source: RawDocument) -> ExtractedDocument:
    suffix = source.path.suffix.lower()
    if suffix == ".pdf":
        sections = extract_pdf_sections(source.path)
    elif suffix in {".html", ".htm"}:
        sections = [ExtractedSection(text=extract_html_text(source.path))]
    elif suffix in {".txt", ".md", ".xml"}:
        sections = [ExtractedSection(text=extract_text_file(source.path))]
    else:
        raise ValueError(f"Unsupported document extension: {suffix}")

    return ExtractedDocument(source=source, sections=sections)


def extract_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def extract_html_text(path: Path) -> str:
    parser = HTMLTextExtractor()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    return parser.get_text()


def extract_pdf_sections(path: Path) -> list[ExtractedSection]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections: list[ExtractedSection] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        sections.append(ExtractedSection(text=text, page_number=index))
    return sections
