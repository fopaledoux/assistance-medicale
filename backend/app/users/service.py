from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import get_password_hash
from app.users.models import User


def get_user_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(User.email == email.lower()))


def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def create_user(
    db: Session,
    *,
    email: str,
    password: str,
    full_name: str | None = None,
    is_superuser: bool | None = None,
) -> User:
    normalized_email = email.lower()
    user = User(
        email=normalized_email,
        hashed_password=get_password_hash(password),
        full_name=full_name,
        is_superuser=bool(is_superuser),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
