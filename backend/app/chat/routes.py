from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.service import get_current_active_user
from app.chat.schemas import ChatSessionRead
from app.chat.service import list_chat_sessions_for_user
from app.db.session import get_db
from app.users.models import User


router = APIRouter(prefix="/chat", tags=["Chat"])


@router.get("/sessions", response_model=list[ChatSessionRead])
def list_chat_sessions(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> list:
    return list_chat_sessions_for_user(db, current_user=current_user)
