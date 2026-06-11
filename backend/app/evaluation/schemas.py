from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RagFeedbackCreate(BaseModel):
    answer_message_id: int
    useful: bool | None = None
    rating: int | None = Field(default=None, ge=1, le=5)

    @model_validator(mode="after")
    def require_feedback_value(self) -> "RagFeedbackCreate":
        if self.useful is None and self.rating is None:
            raise ValueError("feedback utile/pas utile ou note requis")
        return self


class RagFeedbackRead(BaseModel):
    id: int
    answer_message_id: int
    useful: bool | None = None
    rating: int | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
