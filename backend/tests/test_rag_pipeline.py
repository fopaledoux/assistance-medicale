import json

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.chat import models as chat_models
from app.chat.models import ChatMessage
from app.core.config import settings
from app.db.base import Base
from app.db.session import engine
from app.documents import models as document_models  # noqa: F401
from app.evaluation import models as evaluation_models  # noqa: F401
from app.evaluation.models import RagFeedback
from app.main import app
from app.rag import pipeline as rag_pipeline
from app.rag.llm import LLMResponse, OllamaLLMService
from app.rag.pipeline import answer_question, search_relevant_sources
from app.rag.vectorstore import VectorSearchResult
from app.users import models as user_models  # noqa: F401


client = TestClient(app)
alembic_config = Config("alembic.ini")


@pytest.fixture(autouse=True)
def reset_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_ENABLED", False)
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    command.upgrade(alembic_config, "head")


class FakeVectorStore:
    def __init__(self, results: list[VectorSearchResult]) -> None:
        self.results = results
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        *,
        top_k: int,
        min_similarity: float,
    ) -> list[VectorSearchResult]:
        self.queries.append(query)
        return self.results[:top_k]


class FakeLLM(OllamaLLMService):
    def __init__(self) -> None:
        pass

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        assert "Contexte documentaire autorise" in prompt
        return LLMResponse(
            text="Selon la source [S1], une surveillance est recommandee.",
            model="mistral",
            done=True,
            raw={},
        )


def create_user_and_headers() -> tuple[user_models.User, dict[str, str]]:
    payload = {"email": "rag@example.com", "password": "secret-medical"}
    client.post("/auth/register", json=payload)
    login = client.post("/auth/login", json=payload).json()
    headers = {"Authorization": f"Bearer {login['access_token']}"}
    with next_db_session() as db:
        user = db.scalar(select(user_models.User).where(user_models.User.email == payload["email"]))
        assert user is not None
        db.expunge(user)
        return user, headers


class next_db_session:
    def __enter__(self):
        from app.db.session import SessionLocal

        self.db = SessionLocal()
        return self.db

    def __exit__(self, exc_type, exc, tb):
        self.db.close()


def test_answer_question_refuses_when_no_relevant_source() -> None:
    user, _headers = create_user_and_headers()
    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Que faire pour une douleur thoracique ?",
            vectorstore=FakeVectorStore([]),
            llm_service=FakeLLM(),
        )

        messages = list(db.scalars(select(ChatMessage).order_by(ChatMessage.id)))

    assert response.refused is True
    assert response.sources == []
    assert response.cautions
    assert "Aucune source pertinente" in response.answer
    assert response.warning not in response.answer
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[1].role == "assistant"


def test_answer_question_returns_french_answer_sources_and_stores_messages() -> None:
    user, _headers = create_user_and_headers()
    result = VectorSearchResult(
        id="doc1:0001",
        text="Une surveillance clinique est recommandee selon le contexte.",
        similarity=0.82,
        metadata={
            "document_id": "doc1",
            "chunk_id": "doc1:0001",
            "title": "Guide clinique",
            "source": "raw/guide.txt",
            "source_url": "",
            "page": 2,
            "section": "surveillance",
            "document_type": "txt",
        },
        citation={"label": "guide.txt, page 2, chunk 1"},
    )

    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Quelle surveillance est recommandee ?",
            vectorstore=FakeVectorStore([result]),
            llm_service=FakeLLM(),
        )
        stored_answer = db.get(ChatMessage, response.answer_message_id)

    assert response.refused is False
    assert response.sources[0].document_id == "doc1"
    assert response.warning not in response.answer
    stored_payload = json.loads(stored_answer.content)
    assert stored_payload["sources"][0]["chunk_id"] == "doc1:0001"
    assert "confidence" not in stored_payload
    assert "score" not in stored_payload["sources"][0]
    assert "text" not in stored_payload["sources"][0]


def test_answer_question_corrects_medical_typos_before_vector_search() -> None:
    user, _headers = create_user_and_headers()
    result = VectorSearchResult(
        id="doc-typo:0001",
        text="La grippe peut provoquer de la fievre et des symptomes respiratoires.",
        similarity=0.82,
        metadata={
            "document_id": "doc-typo",
            "chunk_id": "doc-typo:0001",
            "title": "Guide grippe",
            "source": "raw/grippe.txt",
            "source_url": "",
            "page": 1,
            "section": "symptomes",
            "document_type": "txt",
        },
        citation={"label": "grippe.txt, page 1, chunk 1"},
    )
    vectorstore = FakeVectorStore([result])

    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Quels sont les symtomes de la grippee ?",
            vectorstore=vectorstore,
            llm_service=FakeLLM(),
        )

    assert vectorstore.queries == ["quels sont les symptomes de la grippe"]
    assert response.refused is False
    assert response.sources[0].chunk_id == "doc-typo:0001"


def test_search_relevant_sources_enriches_context_with_google_scholar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_result = VectorSearchResult(
        id="doc-primary:0001",
        text="La grippe peut provoquer une fievre.",
        similarity=0.82,
        metadata={
            "document_id": "doc-primary",
            "chunk_id": "doc-primary:0001",
            "title": "Guide grippe",
            "source": "raw/grippe.txt",
            "source_url": "",
            "page": 1,
            "section": "symptomes",
            "document_type": "txt",
        },
        citation={"label": "grippe.txt, page 1, chunk 1"},
    )
    scholar_result = VectorSearchResult(
        id="google-scholar:influenza:1",
        text="Influenza studies describe fever, cough and respiratory symptoms.",
        similarity=0.72,
        metadata={
            "document_id": "https://example.org/influenza-study",
            "chunk_id": "google-scholar:influenza:1",
            "title": "Clinical features of influenza infection",
            "source": "Google Scholar",
            "source_url": "https://example.org/influenza-study",
            "page": 0,
            "section": "Journal medical, 2024",
            "document_type": "google_scholar",
            "citation_label": "Clinical features of influenza infection (Google Scholar)",
        },
        citation={"label": "Clinical features of influenza infection (Google Scholar)"},
    )

    class FakeScholarRetriever:
        is_configured = True

        def search(self, query: str, *, top_k: int | None = None):
            assert query == "grippe"
            assert top_k == settings.GOOGLE_SCHOLAR_TOP_K_RESULTS
            return [scholar_result]

    monkeypatch.setattr(
        rag_pipeline,
        "GoogleScholarRetriever",
        lambda: FakeScholarRetriever(),
    )

    results = search_relevant_sources(
        "grippe",
        top_k=2,
        min_similarity=0.2,
        vectorstore=FakeVectorStore([primary_result]),
    )

    assert [result.metadata["source"] for result in results] == [
        "raw/grippe.txt",
        "Google Scholar",
    ]


def test_rag_feedback_is_stored_and_updated_for_answer() -> None:
    user, headers = create_user_and_headers()
    result = VectorSearchResult(
        id="doc-feedback:0001",
        text="Le suivi depend des recommandations disponibles.",
        similarity=0.7,
        metadata={
            "document_id": "doc-feedback",
            "chunk_id": "doc-feedback:0001",
            "title": "Feedback",
            "source": "raw/feedback.txt",
            "source_url": "",
            "page": 0,
            "section": "",
            "document_type": "txt",
        },
        citation={"label": "feedback.txt, chunk 1"},
    )

    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Quelle est la recommandation ?",
            vectorstore=FakeVectorStore([result]),
            llm_service=FakeLLM(),
        )

    first_feedback = client.post(
        "/rag/feedback",
        headers=headers,
        json={
            "answer_message_id": response.answer_message_id,
            "useful": True,
            "rating": 5,
        },
    )
    second_feedback = client.post(
        "/rag/feedback",
        headers=headers,
        json={
            "answer_message_id": response.answer_message_id,
            "useful": False,
            "rating": 2,
        },
    )

    assert first_feedback.status_code == 200
    assert second_feedback.status_code == 200
    assert second_feedback.json()["id"] == first_feedback.json()["id"]
    assert second_feedback.json()["useful"] is False
    assert second_feedback.json()["rating"] == 2

    with next_db_session() as db:
        feedback_rows = list(db.scalars(select(RagFeedback)))

    assert len(feedback_rows) == 1


def test_answer_question_adds_guardrails_for_urgent_diagnosis_request() -> None:
    user, _headers = create_user_and_headers()
    result = VectorSearchResult(
        id="doc2:0001",
        text="Une douleur thoracique peut necessiter une evaluation rapide.",
        similarity=0.9,
        metadata={
            "document_id": "doc2",
            "chunk_id": "doc2:0001",
            "title": "Urgences",
            "source": "raw/urgences.txt",
            "source_url": "",
            "page": 0,
            "section": "triage",
            "document_type": "txt",
        },
        citation={"label": "urgences.txt, chunk 1"},
    )

    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Est-ce que j'ai un infarctus avec cette douleur thoracique ?",
            vectorstore=FakeVectorStore([result]),
            llm_service=FakeLLM(),
        )

    assert "urgent" in response.safety_flags
    assert "diagnostic_definitif" in response.safety_flags
    assert "Je ne peux pas poser de diagnostic definitif" in response.answer
    assert any("services d'urgence" in caution for caution in response.cautions)
    assert response.warning not in response.answer


def test_answer_question_adds_guardrails_for_personal_prescription_request() -> None:
    user, _headers = create_user_and_headers()
    result = VectorSearchResult(
        id="doc3:0001",
        text="La prise de medicaments depend du contexte clinique et des contre-indications.",
        similarity=0.6,
        metadata={
            "document_id": "doc3",
            "chunk_id": "doc3:0001",
            "title": "Medicaments",
            "source": "raw/medicaments.txt",
            "source_url": "",
            "page": 0,
            "section": "",
            "document_type": "txt",
        },
        citation={"label": "medicaments.txt, chunk 1"},
    )

    with next_db_session() as db:
        response = answer_question(
            db,
            current_user=db.get(user_models.User, user.id),
            question="Quel medicament dois-je prendre et quelle dose pour moi ?",
            vectorstore=FakeVectorStore([result]),
            llm_service=FakeLLM(),
        )

    assert "question_dangereuse" in response.safety_flags
    assert "prescription_personnalisee" in response.safety_flags
    assert "Je ne peux pas fournir de prescription personnalisee" in response.answer


def test_rag_ask_requires_authentication() -> None:
    response = client.post("/rag/ask", json={"question": "Bonjour ?"})

    assert response.status_code == 401
