import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.chat import models as chat_models  # noqa: F401
from app.db.base import Base
from app.db.session import engine
from app.documents import models as document_models  # noqa: F401
from app.main import app
from app.users import models as user_models  # noqa: F401


client = TestClient(app)
alembic_config = Config("alembic.ini")


@pytest.fixture(autouse=True)
def reset_database() -> None:
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    command.upgrade(alembic_config, "head")


def test_register_login_and_me() -> None:
    register_response = client.post(
        "/auth/register",
        json={
            "email": "Marie.Test@Example.com",
            "password": "secret-medical",
            "full_name": "Marie Test",
        },
    )

    assert register_response.status_code == 201
    registered_user = register_response.json()
    assert registered_user["email"] == "marie.test@example.com"
    assert registered_user["full_name"] == "Marie Test"
    assert "hashed_password" not in registered_user

    login_response = client.post(
        "/auth/login",
        json={
            "email": "marie.test@example.com",
            "password": "secret-medical",
        },
    )

    assert login_response.status_code == 200
    token = login_response.json()["access_token"]

    me_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert me_response.status_code == 200
    assert me_response.json()["email"] == "marie.test@example.com"
    assert me_response.json()["is_superuser"] is False


def test_register_admin_creates_superuser() -> None:
    register_response = client.post(
        "/auth/register-admin",
        json={
            "email": "Admin@Example.com",
            "password": "secret-medical",
            "full_name": "Admin",
        },
    )

    assert register_response.status_code == 201
    assert register_response.json()["email"] == "admin@example.com"
    assert register_response.json()["is_superuser"] is True


def test_duplicate_registration_is_rejected() -> None:
    payload = {
        "email": "duplicate@example.com",
        "password": "secret-medical",
    }

    assert client.post("/auth/register", json=payload).status_code == 201
    assert client.post("/auth/register", json=payload).status_code == 409


def test_sensitive_routes_require_authentication() -> None:
    assert client.get("/auth/me").status_code == 401
    assert client.get("/documents").status_code == 401
    assert client.get("/chat/sessions").status_code == 401
