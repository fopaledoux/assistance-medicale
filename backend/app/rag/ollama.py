from __future__ import annotations

import logging

import httpx

from app.core.config import settings
from app.rag.prompts import (
    MEDICAL_SYSTEM_PROMPT,
    build_french_clarity_rewrite_prompt,
    build_medical_rag_prompt,
)
from app.rag.types import VectorSearchResult


logger = logging.getLogger(__name__)


class OllamaReformulationError(RuntimeError):
    pass


def format_answer_with_ollama(
    *,
    question: str,
    sources: list[VectorSearchResult],
    safety_cautions: list[str],
    corrected_query: str | None = None,
    rewrite_answer: str | None = None,
    client: httpx.Client | None = None,
) -> str | None:
    """Appel Ollama.

    - Mode génération (rewrite_answer is None) : génération d'une réponse depuis le contexte.
    - Mode reformulation (rewrite_answer fourni) : réécriture en FR clair à partir d'une réponse existante.
    """

    if not settings.LLM_REFORMULATION_ENABLED or not sources:
        return None

    context_blocks = build_google_scholar_context(sources)

    if rewrite_answer is not None:
        prompt = build_french_clarity_rewrite_prompt(
            question=question,
            original_answer=rewrite_answer,
            context_blocks=context_blocks,
        )
    else:
        prompt = build_medical_rag_prompt(
            question=question,
            context_blocks=context_blocks,
            safety_cautions=safety_cautions,
        )
        if corrected_query and corrected_query.strip() and corrected_query.strip() != question.strip():
            prompt = (
                f"Requete corrigee utilisee pour la recherche : {corrected_query.strip()}\n\n"
                f"{prompt}"
            )

    try:
        if client is None:
            with httpx.Client(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as http_client:
                return _call_ollama(
                    http_client,
                    prompt=prompt,
                    model=settings.OLLAMA_REFORMULATION_MODEL,
                )
        return _call_ollama(
            client,
            prompt=prompt,
            model=settings.OLLAMA_REFORMULATION_MODEL,
        )
    except OllamaReformulationError:
        raise
    except Exception as exc:
        logger.warning("Ollama reformulation skipped: %s", exc)
        return None


def build_google_scholar_context(sources: list[VectorSearchResult]) -> list[str]:
    blocks: list[str] = []
    for index, source in enumerate(sources, start=1):
        title = str(source.metadata.get("title") or "Publication scientifique")
        summary = str(source.metadata.get("section") or "")
        cited_by = source.metadata.get("cited_by_total")
        citation = f"citee {cited_by} fois" if cited_by else "citations non precisees"
        source_url = str(source.metadata.get("source_url") or "")
        blocks.append(
            "\n".join(
                [
                    f"[S{index}] {title}",
                    f"Source: Google Scholar, {citation}",
                    f"Lien: {source_url or 'non fourni'}",
                    f"Publication: {summary or 'non precisee'}",
                    f"Extrait: {source.text}",
                ]
            )
        )
    return blocks


def _call_ollama(
    client: httpx.Client,
    *,
    prompt: str,
    model: str,
) -> str | None:
    response = client.post(
        f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": f"{MEDICAL_SYSTEM_PROMPT}\n\n{prompt}",
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
            },
        },
    )
    response.raise_for_status()
    data = response.json()
    answer = str(data.get("response") or "").strip()
    if len(answer) < 20:
        return None
    return answer

