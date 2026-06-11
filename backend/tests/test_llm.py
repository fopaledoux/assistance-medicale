import httpx
import pytest

from app.rag.llm import (
    OllamaGenerationError,
    OllamaLLMService,
    OllamaUnavailableError,
)


def make_client(handler) -> httpx.Client:
    return httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(handler),
    )


def test_ollama_generate_returns_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        payload = request.read().decode("utf-8")
        assert "llama3.2:3b" in payload
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "response": "Bonjour, generation OK.",
                "done": True,
            },
        )

    service = OllamaLLMService(client=make_client(handler), model="llama3.2:3b")

    response = service.generate("Dis bonjour")

    assert response.text == "Bonjour, generation OK."
    assert response.model == "llama3.2:3b"
    assert response.done is True


def test_ollama_generate_uses_langchain_chat_model() -> None:
    class FakeChatModel:
        def __init__(self) -> None:
            self.messages = None

        def invoke(self, messages):
            self.messages = messages
            return type(
                "FakeMessage",
                (),
                {
                    "content": "Bonjour via LangChain.",
                    "response_metadata": {
                        "model": "llama3.2:3b",
                        "done": True,
                    },
                },
            )()

    chat_model = FakeChatModel()
    service = OllamaLLMService(chat_model=chat_model, model="llama3.2:3b")

    response = service.generate("Dis bonjour", system_prompt="Systeme medical")

    assert response.text == "Bonjour via LangChain."
    assert response.model == "llama3.2:3b"
    assert response.done is True
    assert chat_model.messages is not None
    assert [message.type for message in chat_model.messages] == ["system", "human"]


def test_ollama_unavailable_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    service = OllamaLLMService(client=make_client(handler))

    with pytest.raises(OllamaUnavailableError):
        service.generate("Bonjour")


def test_ollama_invalid_response_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    service = OllamaLLMService(client=make_client(handler))

    with pytest.raises(OllamaGenerationError):
        service.generate("Bonjour")


def test_ollama_healthcheck() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": []})

    service = OllamaLLMService(client=make_client(handler))

    assert service.healthcheck() is True
