from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VectorSearchResult:
    id: str
    text: str
    similarity: float
    metadata: dict[str, Any]
    citation: dict[str, Any]
