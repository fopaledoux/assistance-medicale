from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ChatMessageRead(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatSessionRead(BaseModel):
    id: int
    title: str | None = None
    created_at: datetime
    messages: list[ChatMessageRead]

    model_config = ConfigDict(from_attributes=True)
