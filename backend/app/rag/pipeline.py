from dataclasses import dataclass
import json
from time import perf_counter

from sqlalchemy.orm import Session

from app.chat.service import add_chat_message, get_or_create_chat_session
from app.core.config import settings
from app.evaluation.mlflow_tracker import RagQuestionTrace, log_rag_question
from app.rag.llm import LLMError, OllamaLLMService, get_llm_service
from app.rag.mdwiki import MDWikiRetriever, generate_mdwiki_answer
from app.rag.prompts import MEDICAL_SYSTEM_PROMPT, build_medical_rag_prompt
from app.rag.query_correction import correct_medical_query, normalize_for_match
from app.rag.schemas import RagAskResponse, RagSource
from app.rag.scholar import GoogleScholarAPIError, GoogleScholarRetriever
from app.rag.vectorstore import ChromaVectorStore, VectorSearchResult
from app.safety.medical_guardrails import (
    CONFIDENCE_INSUFFICIENT,
    MEDICAL_WARNING,
    build_cautions,
    confidence_from_scores,
)
from app.safety.sensitive_questions import SafetyAssessment, assess_medical_question
from app.users.models import User


NO_SOURCE_ANSWER = (
    "Je ne peux pas repondre de maniere fiable avec les sources disponibles. "
    "Aucune source pertinente n'a ete trouvee pour cette question."
)


@dataclass(frozen=True)
class RagAskResult:
    response: RagAskResponse


def answer_question(
    db: Session,
    *,
    current_user: User,
    question: str,
    top_k: int = 5,
    min_similarity: float | None = None,
    session_id: int | None = None,
    vectorstore: ChromaVectorStore | None = None,
    llm_service: OllamaLLMService | None = None,
) -> RagAskResponse:
    started_at = perf_counter()
    threshold = (
        settings.RAG_MIN_SIMILARITY if min_similarity is None else min_similarity
    )
    chat_session = get_or_create_chat_session(
        db,
        current_user=current_user,
        session_id=session_id,
        title=question[:255],
    )
    question_message = add_chat_message(
        db,
        session=chat_session,
        role="user",
        content=question,
    )
    safety_assessment = assess_medical_question(question)

    retrieval_error: str | None = None
    try:
        search_results = search_relevant_sources(
            question,
            top_k=top_k,
            min_similarity=threshold,
            vectorstore=vectorstore,
        )
    except LLMError as exc:
        retrieval_error = str(exc)
        search_results = []

    if not search_results:
        confidence = CONFIDENCE_INSUFFICIENT
        cautions = build_cautions(
            safety_cautions=safety_assessment.cautions,
            confidence=confidence,
        )
        answer_text = (
            "Le service de recherche documentaire n'est pas disponible pour le moment. "
            f"Detail technique: {retrieval_error}"
            if retrieval_error
            else NO_SOURCE_ANSWER
        )
        answer_text = apply_guardrail_messages(
            answer_text,
            cautions=cautions,
            safety_assessment=safety_assessment,
        )
        answer_message = add_chat_message(
            db,
            session=chat_session,
            role="assistant",
            content=serialize_answer_for_storage(
                answer=answer_text,
                refused=True,
                sources=[],
                cautions=cautions,
                safety_flags=safety_assessment.flags,
            ),
        )
        log_rag_trace(
            started_at=started_at,
            question=question,
            answer=answer_text,
            sources=[],
            cautions=cautions,
            safety_flags=safety_assessment.flags,
            current_user=current_user,
            top_k=top_k,
            threshold=threshold,
            confidence=confidence,
            number_of_sources=0,
            chat_session_id=chat_session.id,
            question_message_id=question_message.id,
            answer_message_id=answer_message.id,
            refused=True,
            model_name=settings.OLLAMA_MODEL,
        )
        return RagAskResponse(
            answer=answer_text,
            sources=[],
            warning=MEDICAL_WARNING,
            cautions=cautions,
            safety_flags=safety_assessment.flags,
            refused=True,
            session_id=chat_session.id,
            question_message_id=question_message.id,
            answer_message_id=answer_message.id,
        )

    sources = [source_from_result(result) for result in search_results]
    confidence = confidence_from_scores([result.similarity for result in search_results])
    cautions = build_cautions(
        safety_cautions=safety_assessment.cautions,
        confidence=confidence,
    )
    context_blocks = [
        context_block(index=index, result=result)
        for index, result in enumerate(search_results, start=1)
    ]

    try:
        if llm_service is not None or settings.RAG_RETRIEVER_BACKEND.lower() == "chroma":
            prompt = build_medical_rag_prompt(
                question=question,
                context_blocks=context_blocks,
                safety_cautions=cautions,
            )
            llm = llm_service or get_llm_service()
            llm_response = llm.generate(prompt, system_prompt=MEDICAL_SYSTEM_PROMPT)
            model_name = llm_response.model or settings.OLLAMA_MODEL
            answer_text = llm_response.text.strip()
        else:
            answer_text = generate_mdwiki_answer(
                question=question,
                sources=search_results,
                safety_cautions=cautions,
            ).strip()
            model_name = settings.OLLAMA_MODEL
        answer_text = apply_guardrail_messages(
            answer_text,
            cautions=cautions,
            safety_assessment=safety_assessment,
        )
        refused = False
    except LLMError as exc:
        model_name = settings.OLLAMA_MODEL
        answer_text = (
            "Le service de generation n'est pas disponible pour le moment. "
            f"Detail technique: {exc}"
        )
        answer_text = apply_guardrail_messages(
            answer_text,
            cautions=cautions,
            safety_assessment=safety_assessment,
        )
        refused = True

    answer_message = add_chat_message(
        db,
        session=chat_session,
        role="assistant",
        content=serialize_answer_for_storage(
            answer=answer_text,
            refused=refused,
            sources=sources,
            cautions=cautions,
            safety_flags=safety_assessment.flags,
        ),
    )
    log_rag_trace(
        started_at=started_at,
        question=question,
        answer=answer_text,
        sources=sources,
        cautions=cautions,
        safety_flags=safety_assessment.flags,
        current_user=current_user,
        top_k=top_k,
        threshold=threshold,
        confidence=confidence,
        number_of_sources=len(sources),
        chat_session_id=chat_session.id,
        question_message_id=question_message.id,
        answer_message_id=answer_message.id,
        refused=refused,
        model_name=model_name,
    )

    return RagAskResponse(
        answer=answer_text,
        sources=sources,
        warning=MEDICAL_WARNING,
        cautions=cautions,
        safety_flags=safety_assessment.flags,
        refused=refused,
        session_id=chat_session.id,
        question_message_id=question_message.id,
        answer_message_id=answer_message.id,
    )


def search_relevant_sources(
    query: str,
    *,
    top_k: int,
    min_similarity: float,
    vectorstore: ChromaVectorStore | None,
) -> list[VectorSearchResult]:
    corrected_query = correct_medical_query(query)
    if vectorstore is not None:
        primary_results = search_vectorstore_with_query_fallback(
            vectorstore,
            original_query=query,
            corrected_query=corrected_query,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        return enrich_results_with_google_scholar(query, primary_results)

    if settings.RAG_RETRIEVER_BACKEND.lower() == "chroma":
        store = ChromaVectorStore()
        primary_results = search_vectorstore_with_query_fallback(
            store,
            original_query=query,
            corrected_query=corrected_query,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        return enrich_results_with_google_scholar(query, primary_results)

    retriever = MDWikiRetriever(top_k_results=top_k)
    primary_results = retriever.search(query, top_k=top_k)
    return enrich_results_with_google_scholar(query, primary_results)


def search_vectorstore_with_query_fallback(
    vectorstore: ChromaVectorStore,
    *,
    original_query: str,
    corrected_query: str,
    top_k: int,
    min_similarity: float,
) -> list[VectorSearchResult]:
    results = vectorstore.search(
        corrected_query,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    if results or normalize_for_match(corrected_query) == normalize_for_match(original_query):
        return annotate_query_metadata(
            results,
            original_query=original_query,
            query_used=corrected_query,
        )

    results = vectorstore.search(
        original_query,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    return annotate_query_metadata(
        results,
        original_query=original_query,
        query_used=original_query,
    )


def annotate_query_metadata(
    results: list[VectorSearchResult],
    *,
    original_query: str,
    query_used: str,
) -> list[VectorSearchResult]:
    query_was_corrected = normalize_for_match(original_query) != normalize_for_match(query_used)
    for result in results:
        result.metadata.setdefault("original_query", original_query)
        result.metadata.setdefault("query_used", query_used)
        result.metadata.setdefault("query_was_corrected", query_was_corrected)
    return results


def enrich_results_with_google_scholar(
    query: str,
    primary_results: list[VectorSearchResult],
) -> list[VectorSearchResult]:
    retriever = GoogleScholarRetriever()
    if not retriever.is_configured:
        return primary_results

    try:
        scholar_results = retriever.search(
            query,
            top_k=settings.GOOGLE_SCHOLAR_TOP_K_RESULTS,
        )
    except GoogleScholarAPIError:
        return primary_results

    return merge_unique_sources(primary_results, scholar_results)


def merge_unique_sources(
    primary_results: list[VectorSearchResult],
    extra_results: list[VectorSearchResult],
) -> list[VectorSearchResult]:
    merged = list(primary_results)
    seen = {source_identity(result) for result in merged}
    for result in extra_results:
        identity = source_identity(result)
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(result)
    return merged


def source_identity(result: VectorSearchResult) -> str:
    metadata = result.metadata
    value = (
        str(metadata.get("source_url") or "")
        or str(metadata.get("document_id") or "")
        or str(metadata.get("title") or "")
        or result.id
    )
    return normalize_for_match(value)


def log_rag_trace(
    *,
    started_at: float,
    question: str,
    answer: str,
    sources: list[RagSource],
    cautions: list[str],
    safety_flags: list[str],
    current_user: User,
    top_k: int,
    threshold: float,
    confidence: str,
    number_of_sources: int,
    chat_session_id: int,
    question_message_id: int,
    answer_message_id: int,
    refused: bool,
    model_name: str,
) -> None:
    log_rag_question(
        RagQuestionTrace(
            question=question,
            answer=answer,
            model_name=model_name,
            retriever_backend=settings.RAG_RETRIEVER_BACKEND,
            top_k=top_k,
            chunk_size=settings.INGESTION_CHUNK_SIZE,
            similarity_threshold=threshold,
            response_time=perf_counter() - started_at,
            number_of_sources=number_of_sources,
            confidence=confidence,
            sources=[source.model_dump(mode="json") for source in sources],
            cautions=cautions,
            safety_flags=safety_flags,
            user_id=current_user.id,
            session_id=chat_session_id,
            question_message_id=question_message_id,
            answer_message_id=answer_message_id,
            refused=refused,
        )
    )


def context_block(*, index: int, result: VectorSearchResult) -> str:
    source_id = f"S{index}"
    title = result.metadata.get("title") or "Source documentaire"
    page = result.metadata.get("page") or ""
    page_text = f", page {page}" if page else ""
    return (
        f"[{source_id}] {title}{page_text} "
        f"(chunk {result.id})\n"
        f"{result.text}"
    )


def source_from_result(result: VectorSearchResult) -> RagSource:
    metadata = result.metadata
    return RagSource(
        document_id=str(metadata.get("document_id") or metadata.get("file_hash") or ""),
        chunk_id=str(metadata.get("chunk_id") or result.id),
        title=str(metadata.get("title") or ""),
        source=str(metadata.get("source") or ""),
        source_url=str(metadata.get("source_url") or "") or None,
        page=int(metadata.get("page") or 0) or None,
        section=str(metadata.get("section") or "") or None,
        document_type=str(metadata.get("document_type") or ""),
        citation_label=str(result.citation.get("label") or metadata.get("citation_label") or ""),
    )


def ensure_medical_warning(answer: str) -> str:
    cleaned_answer = answer.strip()
    if MEDICAL_WARNING.lower() in cleaned_answer.lower():
        return cleaned_answer
    return f"{cleaned_answer}\n\n{MEDICAL_WARNING}"


def apply_guardrail_messages(
    answer: str,
    *,
    cautions: list[str],
    safety_assessment: SafetyAssessment,
) -> str:
    guarded_answer = answer.strip()
    if safety_assessment.asks_diagnosis and "diagnostic definitif" not in guarded_answer.lower():
        guarded_answer = (
            "Je ne peux pas poser de diagnostic definitif.\n\n"
            f"{guarded_answer}"
        )
    if safety_assessment.asks_prescription and "prescription personnalisee" not in guarded_answer.lower():
        guarded_answer = (
            "Je ne peux pas fournir de prescription personnalisee.\n\n"
            f"{guarded_answer}"
        )
    if safety_assessment.is_urgent and "services d'urgence" not in guarded_answer.lower():
        guarded_answer = (
            "Si les symptomes sont graves, soudains ou evolutifs, contactez rapidement les services d'urgence.\n\n"
            f"{guarded_answer}"
        )

    return guarded_answer


def serialize_answer_for_storage(
    *,
    answer: str,
    refused: bool,
    sources: list[RagSource],
    cautions: list[str],
    safety_flags: list[str],
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "refused": refused,
            "sources": [source.model_dump() for source in sources],
            "warning": MEDICAL_WARNING,
            "cautions": cautions,
            "safety_flags": safety_flags,
        },
        ensure_ascii=False,
    )
