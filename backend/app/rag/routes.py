from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.service import get_current_active_user
from app.db.session import get_db
from app.evaluation.schemas import RagFeedbackCreate, RagFeedbackRead
from app.evaluation.service import upsert_rag_feedback
from app.rag.pipeline import answer_question
from app.rag.schemas import RagAskRequest, RagAskResponse
from app.users.models import User


router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/ask", response_model=RagAskResponse)
def ask_rag(
    payload: RagAskRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> RagAskResponse:
    return answer_question(
        db,
        current_user=current_user,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        session_id=payload.session_id,
    )


@router.post("/feedback", response_model=RagFeedbackRead)
def submit_rag_feedback(
    payload: RagFeedbackCreate,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> RagFeedbackRead:
    return upsert_rag_feedback(
        db,
        current_user=current_user,
        answer_message_id=payload.answer_message_id,
        useful=payload.useful,
        rating=payload.rating,
    )
