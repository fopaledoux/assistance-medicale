from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.core.config import settings


class LLMError(Exception):
    """Base exception for LLM service errors."""


class OllamaUnavailableError(LLMError):
    """Raised when Ollama cannot be reached."""


class OllamaTimeoutError(LLMError):
    """Raised when Ollama does not answer before the configured timeout."""


class OllamaGenerationError(LLMError):
    """Raised when Ollama responds but generation fails."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    done: bool
    raw: dict[str, Any]


class OllamaLLMService:
    def __init__(
        self,
        *,
        base_url: str = settings.OLLAMA_BASE_URL,
        model: str = settings.OLLAMA_MODEL,
        timeout_seconds: float = settings.OLLAMA_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        chat_model: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._chat_model = chat_model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = settings.OLLAMA_TEMPERATURE,
        num_predict: int = settings.OLLAMA_NUM_PREDICT,
    ) -> LLMResponse:
        if self._client is None:
            return self._generate_with_langchain(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                num_predict=num_predict,
            )

        payload = self._build_legacy_generate_payload(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            num_predict=num_predict,
        )

        try:
            response = self._post_generate(payload)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama did not answer within {self.timeout_seconds:.0f}s at "
                f"{self.base_url}. The model may still be loading or the RAG "
                "context may be too large for the current machine."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaUnavailableError(
                f"Ollama is unavailable at {self.base_url}. "
                "Start Ollama and pull the configured model."
            ) from exc

        if response.status_code >= 500:
            raise OllamaUnavailableError(
                f"Ollama returned {response.status_code}: {response.text}"
            )
        if response.status_code >= 400:
            raise OllamaGenerationError(
                f"Ollama rejected the request ({response.status_code}): {response.text}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaGenerationError("Ollama returned invalid JSON.") from exc

        generated_text = data.get("response")
        if not isinstance(generated_text, str):
            raise OllamaGenerationError("Ollama response is missing generated text.")

        return LLMResponse(
            text=generated_text,
            model=str(data.get("model") or self.model),
            done=bool(data.get("done", False)),
            raw=data,
        )

    def _generate_with_langchain(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        num_predict: int,
    ) -> LLMResponse:
        chat_model = self._chat_model or self._create_chat_model(
            temperature=temperature,
            num_predict=num_predict,
        )
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        try:
            response = chat_model.invoke(messages)
        except TimeoutError as exc:
            raise OllamaTimeoutError(
                f"Ollama did not answer within {self.timeout_seconds:.0f}s at "
                f"{self.base_url}. The model may still be loading or the RAG "
                "context may be too large for the current machine."
            ) from exc
        except Exception as exc:
            raise OllamaUnavailableError(
                f"Ollama is unavailable at {self.base_url}. "
                "Start Ollama and pull the configured model."
            ) from exc

        content = response.content
        if isinstance(content, list):
            generated_text = "\n".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        else:
            generated_text = str(content)

        if not generated_text:
            raise OllamaGenerationError("Ollama response is missing generated text.")

        metadata = dict(getattr(response, "response_metadata", {}) or {})
        return LLMResponse(
            text=generated_text,
            model=str(metadata.get("model") or metadata.get("model_name") or self.model),
            done=bool(metadata.get("done", True)),
            raw=metadata,
        )

    def _create_chat_model(
        self,
        *,
        temperature: float,
        num_predict: int,
    ) -> ChatOllama:
        common_kwargs: dict[str, Any] = {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": temperature,
            "num_predict": num_predict,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        }
        try:
            return ChatOllama(
                **common_kwargs,
                client_kwargs={"timeout": self.timeout_seconds},
            )
        except TypeError:
            return ChatOllama(**common_kwargs)

    def _build_legacy_generate_payload(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        num_predict: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        return payload

    def healthcheck(self) -> bool:
        try:
            response = self._get_tags()
        except httpx.RequestError:
            return False
        return response.status_code < 500

    def _post_generate(self, payload: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return self._client.post("/api/generate", json=payload)

        with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
            return client.post("/api/generate", json=payload)

    def _get_tags(self) -> httpx.Response:
        if self._client is not None:
            return self._client.get("/api/tags")

        with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
            return client.get("/api/tags")


def get_llm_service() -> OllamaLLMService:
    return OllamaLLMService()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generation simple via LangChain/Ollama.")
    parser.add_argument("prompt")
    parser.add_argument("--system", default=None)
    parser.add_argument("--temperature", type=float, default=settings.OLLAMA_TEMPERATURE)
    parser.add_argument("--num-predict", type=int, default=settings.OLLAMA_NUM_PREDICT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = get_llm_service()
    try:
        result = service.generate(
            args.prompt,
            system_prompt=args.system,
            temperature=args.temperature,
            num_predict=args.num_predict,
        )
    except LLMError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(1) from exc

    print(
        json.dumps(
            {
                "ok": True,
                "model": result.model,
                "done": result.done,
                "response": result.text,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
