from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.chat.models import ChatMessage
from app.evaluation.models import RagFeedback
from app.users.models import User


def upsert_rag_feedback(
    db: Session,
    *,
    current_user: User,
    answer_message_id: int,
    useful: bool | None,
    rating: int | None,
) -> RagFeedback:
    answer_message = db.scalar(
        select(ChatMessage)
        .where(ChatMessage.id == answer_message_id)
        .options(selectinload(ChatMessage.session))
    )
    if (
        answer_message is None
        or answer_message.role != "assistant"
        or answer_message.session.user_id != current_user.id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reponse introuvable pour cet utilisateur",
        )

    feedback = db.scalar(
        select(RagFeedback).where(
            RagFeedback.user_id == current_user.id,
            RagFeedback.answer_message_id == answer_message_id,
        )
    )
    if feedback is None:
        feedback = RagFeedback(
            user_id=current_user.id,
            answer_message_id=answer_message_id,
            useful=useful,
            rating=rating,
        )
        db.add(feedback)
    else:
        feedback.useful = useful
        feedback.rating = rating

    db.commit()
    db.refresh(feedback)
    return feedback
