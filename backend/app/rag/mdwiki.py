from __future__ import annotations

import re
from typing import Any

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import OllamaLLM

from app.core.config import settings
from app.rag.llm import LLMError
from app.rag.query_correction import correct_medical_query, normalize_for_match
from app.rag.vectorstore import VectorSearchResult


HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MEDICAL_SOURCE_KEYWORDS = {
    "accident vasculaire",
    "anatomie",
    "antibiotique",
    "bacterie",
    "biologie",
    "biomedical",
    "cancer",
    "cardiologie",
    "chirurgie",
    "clinique",
    "diagnostic",
    "douleur",
    "epidemiologie",
    "examen medical",
    "facteur de risque",
    "fievre",
    "hopital",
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
    "physiologie",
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

MDWIKI_PROMPT = ChatPromptTemplate.from_template(
    """
Tu es un assistant medical. Reponds a la question en te basant uniquement sur les sources de reference fournies.
Si tu ne trouves pas la reponse dans les sources, dis que tu ne sais pas.
Tu reponds toujours en francais.
Tu ne poses jamais de diagnostic definitif.
Tu ne prescris pas de traitement personnalise.
N'ajoute pas l'avertissement medical final dans le texte genere; l'application l'affiche separement.

Garde-fous detectes :
{safety_cautions}

Sources de reference :
{context}

Question : {question}
""".strip()
)


class MDWikiRetriever:
    def __init__(
        self,
        *,
        lang: str = settings.WIKIPEDIA_LANG,
        top_k_results: int = settings.WIKIPEDIA_TOP_K_RESULTS,
        max_chars_per_doc: int = settings.WIKIPEDIA_MAX_CHARS_PER_DOC,
        medical_only: bool = settings.WIKIPEDIA_MEDICAL_ONLY,
        medical_search_multiplier: int = settings.WIKIPEDIA_MEDICAL_SEARCH_MULTIPLIER,
        retriever: Any | None = None,
    ) -> None:
        self.lang = lang
        self.top_k_results = top_k_results
        self.max_chars_per_doc = max_chars_per_doc
        self.medical_only = medical_only
        self.medical_search_multiplier = max(1, medical_search_multiplier)
        self._retriever = retriever

    def search(self, query: str, *, top_k: int | None = None) -> list[VectorSearchResult]:
        limit = top_k or self.top_k_results
        corrected_query = correct_medical_query(query)
        results = self._search_once(corrected_query, limit=limit)
        if results or normalize_for_match(corrected_query) == normalize_for_match(query):
            return annotate_query_metadata(
                results,
                original_query=query,
                query_used=corrected_query,
            )

        results = self._search_once(query, limit=limit)
        return annotate_query_metadata(
            results,
            original_query=query,
            query_used=query,
        )

    def _search_once(self, query: str, *, limit: int) -> list[VectorSearchResult]:
        candidate_limit = self._candidate_limit(limit)
        retriever = self._retriever or self._create_retriever(top_k=candidate_limit)
        try:
            documents = self._invoke_retriever(retriever, query)
        except Exception:
            if self._retriever is not None:
                raise
            return self._search_with_mediawiki_api(
                query,
                limit=limit,
                candidate_limit=candidate_limit,
            )

        results = [
            self._document_to_result(document, index=index)
            for index, document in enumerate(documents[:candidate_limit], start=1)
            if str(getattr(document, "page_content", "")).strip()
        ]
        return self._filter_results(results)[:limit]

    def _create_retriever(self, *, top_k: int | None) -> Any:
        try:
            from langchain_community.retrievers import WikipediaRetriever
        except ImportError as exc:
            raise LLMError(
                "Le moteur RAG Wikipedia requiert les dependances "
                "`langchain-community` et `wikipedia`."
            ) from exc

        return WikipediaRetriever(
            lang=self.lang,
            load_all_available_meta=True,
            top_k_results=top_k or self.top_k_results,
        )

    @staticmethod
    def _invoke_retriever(retriever: Any, query: str) -> list[Any]:
        if hasattr(retriever, "invoke"):
            return list(retriever.invoke(query))
        if hasattr(retriever, "get_relevant_documents"):
            return list(retriever.get_relevant_documents(query))
        raise LLMError("Le retriever Wikipedia configure n'est pas compatible LangChain.")

    def _search_with_mediawiki_api(
        self,
        query: str,
        *,
        limit: int,
        candidate_limit: int,
    ) -> list[VectorSearchResult]:
        base_url = f"https://{self.lang}.wikipedia.org/w/api.php"
        headers = {
            "User-Agent": (
                "medical-rag-assistant/0.1 "
                "(educational medical RAG; contact: local-development)"
            )
        }
        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                search_response = client.get(
                    base_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": candidate_limit,
                        "format": "json",
                        "utf8": 1,
                    },
                )
                search_response.raise_for_status()
                search_data = search_response.json()
                titles = [
                    item["title"]
                    for item in search_data.get("query", {}).get("search", [])
                    if item.get("title")
                ]
                if not titles:
                    return []

                pages_response = client.get(
                    base_url,
                    params={
                        "action": "query",
                        "prop": "categories|extracts|info",
                        "cllimit": "max",
                        "clshow": "!hidden",
                        "explaintext": 1,
                        "inprop": "url",
                        "redirects": 1,
                        "titles": "|".join(titles),
                        "format": "json",
                        "utf8": 1,
                    },
                )
                pages_response.raise_for_status()
                pages_data = pages_response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(
                "Le service Wikipedia n'est pas accessible ou n'a pas retourne "
                "une reponse exploitable."
            ) from exc

        pages = pages_data.get("query", {}).get("pages", {})
        pages_by_title = {
            page.get("title"): page
            for page in pages.values()
            if isinstance(page, dict) and page.get("title")
        }
        results = []
        for index, title in enumerate(titles, start=1):
            page = pages_by_title.get(title)
            if not page:
                continue
            result = self._mediawiki_page_to_result(page, index=index)
            if result.text:
                results.append(result)
        return self._filter_results(results)[:limit]

    def _candidate_limit(self, limit: int) -> int:
        if not self.medical_only:
            return limit
        return min(20, max(limit, limit * self.medical_search_multiplier))

    def _filter_results(
        self,
        results: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        if not self.medical_only:
            return results
        return [result for result in results if is_medical_source(result)]

    def _document_to_result(self, document: Any, *, index: int) -> VectorSearchResult:
        metadata = dict(getattr(document, "metadata", {}) or {})
        title = str(metadata.get("title") or f"Article Wikipedia {index}")
        source_url = str(metadata.get("source") or metadata.get("url") or "")
        chunk_id = f"wikipedia:{slugify(title)}:{index}"
        text = str(getattr(document, "page_content", "")).strip()
        if self.max_chars_per_doc > 0:
            text = text[: self.max_chars_per_doc].strip()

        source_metadata = {
            "document_id": source_url or title,
            "chunk_id": chunk_id,
            "title": title,
            "source": "Wikipedia",
            "source_url": source_url,
            "page": 0,
            "section": str(metadata.get("summary") or ""),
            "document_type": "wikipedia",
            "citation_label": f"{title} (Wikipedia)",
            "categories": metadata.get("categories") or "",
        }
        return VectorSearchResult(
            id=chunk_id,
            text=text,
            similarity=0.8,
            metadata=source_metadata,
            citation={
                "label": source_metadata["citation_label"],
                "source_path": "Wikipedia",
                "source_url": source_url,
                "page_number": 0,
                "chunk_id": chunk_id,
            },
        )

    def _mediawiki_page_to_result(
        self,
        page: dict[str, Any],
        *,
        index: int,
    ) -> VectorSearchResult:
        title = str(page.get("title") or f"Article Wikipedia {index}")
        source_url = str(page.get("fullurl") or page.get("canonicalurl") or "")
        chunk_id = f"wikipedia:{slugify(title)}:{index}"
        text = clean_wikipedia_text(str(page.get("extract") or ""))
        if self.max_chars_per_doc > 0:
            text = text[: self.max_chars_per_doc].strip()

        source_metadata = {
            "document_id": source_url or title,
            "chunk_id": chunk_id,
            "title": title,
            "source": "Wikipedia",
            "source_url": source_url,
            "page": 0,
            "section": "",
            "document_type": "wikipedia",
            "citation_label": f"{title} (Wikipedia)",
            "categories": " ".join(
                str(category.get("title") or "")
                for category in page.get("categories", [])
                if isinstance(category, dict)
            ),
        }
        return VectorSearchResult(
            id=chunk_id,
            text=text,
            similarity=0.8,
            metadata=source_metadata,
            citation={
                "label": source_metadata["citation_label"],
                "source_path": "Wikipedia",
                "source_url": source_url,
                "page_number": 0,
                "chunk_id": chunk_id,
            },
        )


def build_mdwiki_context(results: list[VectorSearchResult]) -> str:
    return "\n\n".join(
        (
            f"[S{index}] {result.metadata.get('title') or 'Source documentaire'} "
            f"({result.metadata.get('source') or 'source'})\n"
            f"{result.text}"
        )
        for index, result in enumerate(results, start=1)
    )


def generate_mdwiki_answer(
    *,
    question: str,
    sources: list[VectorSearchResult],
    safety_cautions: list[str],
    llm: Any | None = None,
) -> str:
    context = build_mdwiki_context(sources)
    cautions = "\n".join(f"- {caution}" for caution in safety_cautions) or "- Aucun garde-fou specifique detecte."
    model = llm or create_ollama_lcel_llm()
    chain = (
        {
            "context": RunnableLambda(lambda _question: context),
            "safety_cautions": RunnableLambda(lambda _question: cautions),
            "question": RunnablePassthrough(),
        }
        | MDWIKI_PROMPT
        | model
    )
    try:
        response = chain.invoke(question)
    except Exception as exc:
        raise LLMError(
            "Le moteur LCEL Wikipedia/Ollama n'est pas disponible pour le moment."
        ) from exc
    return str(response)


def create_ollama_lcel_llm() -> OllamaLLM:
    return OllamaLLM(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.OLLAMA_TEMPERATURE,
        num_predict=settings.OLLAMA_NUM_PREDICT,
        keep_alive=settings.OLLAMA_KEEP_ALIVE,
    )


def slugify(value: str) -> str:
    slug = "".join(character.lower() if character.isalnum() else "-" for character in value)
    return "-".join(part for part in slug.split("-") if part)[:80] or "article"


def clean_wikipedia_text(value: str) -> str:
    without_tags = HTML_TAG_PATTERN.sub("", value)
    return " ".join(without_tags.split())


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


def annotate_query_metadata(
    results: list[VectorSearchResult],
    *,
    original_query: str,
    query_used: str,
) -> list[VectorSearchResult]:
    query_was_corrected = normalize_for_match(original_query) != normalize_for_match(query_used)
    for result in results:
        result.metadata.update(
            {
                "original_query": original_query,
                "query_used": query_used,
                "query_was_corrected": query_was_corrected,
            }
        )
    return results
