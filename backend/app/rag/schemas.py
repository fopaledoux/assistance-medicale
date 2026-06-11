from pydantic import BaseModel, Field


class RagAskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    session_id: int | None = None


class RagSource(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    source: str
    source_url: str | None = None
    page: int | None = None
    section: str | None = None
    document_type: str
    citation_label: str


class RagAskResponse(BaseModel):
    answer: str
    sources: list[RagSource]
    warning: str
    cautions: list[str]
    safety_flags: list[str]
    refused: bool
    session_id: int
    question_message_id: int
    answer_message_id: int
