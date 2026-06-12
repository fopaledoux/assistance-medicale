import httpx

from app.core.config import settings
from app.rag.ollama import format_answer_with_ollama
from app.rag.types import VectorSearchResult


def test_format_answer_with_ollama_uses_configured_model(monkeypatch) -> None:
    monkeypatch.setattr(settings, "LLM_REFORMULATION_ENABLED", True)
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://ollama-test")
    monkeypatch.setattr(settings, "OLLAMA_REFORMULATION_MODEL", "llama3.2:3b")


    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://ollama-test/api/generate"
        payload = request.read().decode("utf-8")
        assert "llama3.2:3b" in payload
        assert "Contexte documentaire autorise" in payload
        return httpx.Response(
            200,
            json={
                "response": (
                    "Les sources scientifiques indiquent que la grippe peut "
                    "provoquer une fievre, une toux et une fatigue importante."
                )
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = VectorSearchResult(
        id="scholar:grippe:1",
        text="Influenza infection studies describe fever, cough and fatigue.",
        similarity=0.72,
        metadata={
            "title": "Influenza clinical study",
            "source": "Google Scholar",
            "source_url": "https://example.org/influenza-study",
            "section": "A Dupont - Journal medical, 2024",
            "cited_by_total": 12,
        },
        citation={"label": "Influenza clinical study (Google Scholar)"},
    )

    answer = format_answer_with_ollama(
        question="Quels sont les symptomes de la grippe ?",
        corrected_query="quels sont les symptomes de la grippe",
        sources=[source],
        safety_cautions=[],
        client=client,
    )

    assert answer is not None
    assert "fievre" in answer
