from __future__ import annotations

import re
from typing import Any

import httpx

from app.core.config import settings
from app.rag.ollama import format_answer_with_ollama
from app.rag.query_correction import (
    QUESTION_STOPWORDS,
    TOKEN_PATTERN,
    correct_medical_query,
    normalize_for_match,
)
from app.rag.types import VectorSearchResult


SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")

MEDICAL_SOURCE_KEYWORDS = {
    "accident vasculaire",
    "anatomie",
    "antibiotique",
    "bacterie",
    "biologie",
    "biomedical",
    "bronchite",
    "cancer",
    "cardiologie",
    "chirurgie",
    "clinique",
    "clinical",
    "diabete",
    "diagnostic",
    "disease",
    "douleur",
    "epidemiologie",
    "examen medical",
    "facteur de risque",
    "fievre",
    "grippe",
    "hopital",
    "hypertension",
    "influenza",
    "infection",
    "infectieuse",
    "infectieux",
    "maladie",
    "medecin",
    "medecine",
    "medicament",
    "neurologie",
    "patient",
    "pathologie",
    "pharmacologie",
    "patient",
    "physiologie",
    "pneumonie",
    "respiratory",
    "psychiatrie",
    "sante",
    "soin",
    "symptome",
    "syndrome",
    "therapie",
    "traitement",
    "vaccin",
    "virus",
}

class GoogleScholarAPIError(RuntimeError):
    pass


class GoogleScholarRetriever:
    def __init__(
        self,
        *,
        api_key: str | None = settings.GOOGLE_SCHOLAR_SERPAPI_KEY,
        top_k_results: int = settings.GOOGLE_SCHOLAR_TOP_K_RESULTS,
        lang: str = settings.GOOGLE_SCHOLAR_LANG,
        timeout_seconds: float = settings.GOOGLE_SCHOLAR_TIMEOUT_SECONDS,
        medical_only: bool = settings.GOOGLE_SCHOLAR_MEDICAL_ONLY,
        enabled: bool = settings.GOOGLE_SCHOLAR_ENABLED,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.top_k_results = top_k_results
        self.lang = lang
        self.timeout_seconds = timeout_seconds
        self.medical_only = medical_only
        self.enabled = enabled
        self._client = client

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.api_key)

    def search(self, query: str, *, top_k: int | None = None) -> list[VectorSearchResult]:
        if not self.is_configured:
            return []

        limit = top_k or self.top_k_results
        corrected_query = correct_medical_query(query)
        try:
            if self._client is None:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    return self._search_with_fallback(
                        client,
                        original_query=query,
                        corrected_query=corrected_query,
                        limit=limit,
                    )
            return self._search_with_fallback(
                self._client,
                original_query=query,
                corrected_query=corrected_query,
                limit=limit,
            )
        except (httpx.HTTPError, ValueError) as exc:
            raise GoogleScholarAPIError(
                "Le service Google Scholar via SerpAPI n'est pas accessible ou "
                "n'a pas retourne une reponse exploitable."
            ) from exc

    def _search_with_fallback(
        self,
        client: httpx.Client,
        *,
        original_query: str,
        corrected_query: str,
        limit: int,
    ) -> list[VectorSearchResult]:
        results = self._search_with_client(
            client,
            query=corrected_query,
            original_query=original_query,
            limit=limit,
        )
        if results or normalize_for_match(corrected_query) == normalize_for_match(original_query):
            return results
        return self._search_with_client(
            client,
            query=original_query,
            original_query=original_query,
            limit=limit,
        )

    def _search_with_client(
        self,
        client: httpx.Client,
        *,
        query: str,
        original_query: str,
        limit: int,
    ) -> list[VectorSearchResult]:
        response = client.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google_scholar",
                "q": query,
                "hl": self.lang,
                "num": limit,
                "api_key": self.api_key,
            },
        )
        response.raise_for_status()
        data = response.json()
        if data.get("error"):
            raise GoogleScholarAPIError(str(data["error"]))

        results = [
            self._organic_result_to_source(
                item,
                index=index,
                original_query=original_query,
                query_used=query,
            )
            for index, item in enumerate(data.get("organic_results", []), start=1)
            if isinstance(item, dict)
        ]
        results = [result for result in results if result.text]
        if self.medical_only:
            results = [result for result in results if is_medical_source(result)]
        return results[:limit]

    def _organic_result_to_source(
        self,
        item: dict[str, Any],
        *,
        index: int,
        original_query: str,
        query_used: str,
    ) -> VectorSearchResult:
        title = str(item.get("title") or f"Publication Google Scholar {index}")
        source_url = str(item.get("link") or "")
        publication_info = item.get("publication_info") or {}
        publication_summary = (
            str(publication_info.get("summary") or "")
            if isinstance(publication_info, dict)
            else ""
        )
        snippet = str(item.get("snippet") or "")
        cited_by = item.get("inline_links", {}).get("cited_by", {})
        cited_by_total = (
            int(cited_by.get("total") or 0) if isinstance(cited_by, dict) else 0
        )
        result_id = str(item.get("result_id") or slugify(title))
        chunk_id = f"google-scholar:{slugify(result_id)}:{index}"
        text = " ".join(part for part in [title, publication_summary, snippet] if part)

        metadata = {
            "document_id": source_url or result_id,
            "chunk_id": chunk_id,
            "title": title,
            "source": "Google Scholar",
            "source_url": source_url,
            "page": 0,
            "section": publication_summary,
            "document_type": "google_scholar",
            "citation_label": f"{title} (Google Scholar)",
            "categories": publication_summary,
            "cited_by_total": cited_by_total,
            "original_query": original_query,
            "query_used": query_used,
            "query_was_corrected": normalize_for_match(original_query)
            != normalize_for_match(query_used),
        }
        return VectorSearchResult(
            id=chunk_id,
            text=text.strip(),
            similarity=0.72,
            metadata=metadata,
            citation={
                "label": metadata["citation_label"],
                "source_path": "Google Scholar",
                "source_url": source_url,
                "page_number": 0,
                "chunk_id": chunk_id,
            },
        )


def generate_scholar_answer(
    *,
    question: str,
    sources: list[VectorSearchResult],
    safety_cautions: list[str],
    corrected_query: str | None = None,
) -> str:
    if not sources:
        return "Je ne sais pas avec les sources scientifiques disponibles."

    ollama_answer = format_answer_with_ollama(
        question=question,
        sources=sources,
        safety_cautions=safety_cautions,
        corrected_query=corrected_query,
    )
    if ollama_answer:
        return ensure_source_line(
            maybe_prefix_corrected_query(
                ollama_answer,
                question=question,
                corrected_query=corrected_query,
            ),
            sources=sources,
        )

    selected_sentences = select_answer_sentences(question, sources)
    if not selected_sentences:
        selected_sentences = [
            sentence
            for source in sources[:2]
            for sentence in split_sentences(source.text)
        ][:3]
    if not selected_sentences:
        return "Je ne sais pas avec les sources scientifiques disponibles."

    titles = [
        str(source.metadata.get("title") or "publication scientifique")
        for source in sources[:3]
    ]
    intro = (
        "Les publications medicales trouvees via Google Scholar suggerent que "
        + " ".join(selected_sentences)
    )
    if corrected_query and normalize_for_match(corrected_query) != normalize_for_match(question):
        intro = (
            f"J'ai interprete la recherche comme: \"{corrected_query}\".\n\n"
            f"{intro}"
        )

    source_line = "Sources retenues: " + "; ".join(titles) + "."
    return f"{intro}\n\n{source_line}"


def maybe_prefix_corrected_query(
    answer: str,
    *,
    question: str,
    corrected_query: str | None,
) -> str:
    if not corrected_query or normalize_for_match(corrected_query) == normalize_for_match(question):
        return answer.strip()
    if "interprete la recherche" in normalize_for_match(answer):
        return answer.strip()
    return f"J'ai interprete la recherche comme: \"{corrected_query}\".\n\n{answer.strip()}"


def ensure_source_line(answer: str, *, sources: list[VectorSearchResult]) -> str:
    if "sources retenues" in normalize_for_match(answer):
        return answer.strip()
    titles = [
        str(source.metadata.get("title") or "publication scientifique")
        for source in sources[:3]
    ]
    return f"{answer.strip()}\n\nSources retenues: {'; '.join(titles)}."


def select_answer_sentences(
    question: str,
    sources: list[VectorSearchResult],
    *,
    max_sentences: int = 4,
) -> list[str]:
    question_terms = question_keywords(question) | question_keywords(correct_medical_query(question))
    scored_sentences: list[tuple[int, int, str]] = []
    for source_index, source in enumerate(sources):
        for sentence in split_sentences(source.text):
            normalized_sentence = normalize_for_match(sentence)
            score = sum(1 for term in question_terms if term in normalized_sentence)
            if score > 0:
                scored_sentences.append((score, -source_index, sentence.strip()))

    scored_sentences.sort(reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for _score, _source_rank, sentence in scored_sentences:
        normalized = normalize_for_match(sentence)
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    return selected


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in SENTENCE_PATTERN.split(text)
        if len(sentence.strip()) >= 35
    ]


def question_keywords(question: str) -> set[str]:
    normalized = normalize_for_match(question)
    return {
        token
        for token in TOKEN_PATTERN.findall(normalized)
        if len(token) >= 4 and token not in QUESTION_STOPWORDS
    }


def slugify(value: str) -> str:
    slug = "".join(character.lower() if character.isalnum() else "-" for character in value)
    return "-".join(part for part in slug.split("-") if part)[:80] or "publication"


def is_medical_source(result: VectorSearchResult) -> bool:
    metadata = result.metadata
    metadata_haystack = normalize_for_match(
        " ".join(
            [
                str(metadata.get("title") or ""),
                str(metadata.get("section") or ""),
                str(metadata.get("categories") or ""),
            ]
        )
    )
    if any(keyword in metadata_haystack for keyword in MEDICAL_SOURCE_KEYWORDS):
        return True

    text_haystack = normalize_for_match(result.text[:1200])
    matches = {
        keyword
        for keyword in MEDICAL_SOURCE_KEYWORDS
        if keyword in text_haystack
    }
    return len(matches) >= 2
