from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth.schemas import AuthenticatedUser, LoginRequest, RegisterRequest, Token
from app.auth.service import authenticate_user, get_current_active_user
from app.core.security import create_access_token
from app.db.session import get_db
from app.users.models import User
from app.users.service import create_user, get_user_by_email


router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/register",
    response_model=AuthenticatedUser,
    status_code=status.HTTP_201_CREATED,
)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> User:
    return register_user(payload, db=db, is_superuser=False)


@router.post(
    "/register-admin",
    response_model=AuthenticatedUser,
    status_code=status.HTTP_201_CREATED,
)
def register_admin(payload: RegisterRequest, db: Session = Depends(get_db)) -> User:
    return register_user(payload, db=db, is_superuser=True)


def register_user(
    payload: RegisterRequest, *, db: Session, is_superuser: bool
) -> User:
    existing_user = get_user_by_email(db, payload.email)
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Un compte existe deja avec cet email",
        )

    return create_user(
        db,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
        is_superuser=is_superuser,
    )


@router.post("/login", response_model=Token)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> Token:
    user = authenticate_user(db, email=payload.email, password=payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email ou mot de passe invalide",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return Token(access_token=create_access_token(str(user.id)))


@router.get("/me", response_model=AuthenticatedUser)
def read_current_user(
    current_user: User = Depends(get_current_active_user),
) -> User:
    return current_user
