from sqlalchemy.orm import Session
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.chat.models import ChatMessage, ChatSession
from app.users.models import User


def create_chat_session(
    db: Session,
    *,
    current_user: User,
    title: str | None = None,
) -> ChatSession:
    session = ChatSession(user_id=current_user.id, title=title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_or_create_chat_session(
    db: Session,
    *,
    current_user: User,
    session_id: int | None = None,
    title: str | None = None,
) -> ChatSession:
    if session_id is not None:
        session = db.get(ChatSession, session_id)
        if session is not None and session.user_id == current_user.id:
            return session

    return create_chat_session(db, current_user=current_user, title=title)


def add_chat_message(
    db: Session,
    *,
    session: ChatSession,
    role: str,
    content: str,
) -> ChatMessage:
    message = ChatMessage(session_id=session.id, role=role, content=content)
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def list_chat_sessions_for_user(db: Session, *, current_user: User) -> list[ChatSession]:
    return list(
        db.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == current_user.id)
            .options(selectinload(ChatSession.messages))
            .order_by(ChatSession.created_at.desc(), ChatSession.id.desc())
        )
    )
