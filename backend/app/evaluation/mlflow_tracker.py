from dataclasses import dataclass
from typing import Any
import logging

from app.core.config import settings
from app.safety.medical_guardrails import (
    CONFIDENCE_HIGH,
    CONFIDENCE_INSUFFICIENT,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
)


logger = logging.getLogger(__name__)


MAX_PREVIEW_CHARS = 500


CONFIDENCE_SCORE_BY_LABEL = {
    CONFIDENCE_HIGH: 1.0,
    CONFIDENCE_MEDIUM: 0.66,
    CONFIDENCE_LOW: 0.33,
    CONFIDENCE_INSUFFICIENT: 0.0,
}


@dataclass(frozen=True)
class RagQuestionTrace:
    question: str
    answer: str
    model_name: str
    retriever_backend: str
    top_k: int
    chunk_size: int
    similarity_threshold: float
    response_time: float
    number_of_sources: int
    confidence: str
    sources: list[dict[str, Any]]
    cautions: list[str]
    safety_flags: list[str]
    user_id: int
    session_id: int
    question_message_id: int
    answer_message_id: int
    refused: bool


def confidence_score(confidence: str) -> float:
    return CONFIDENCE_SCORE_BY_LABEL.get(confidence, 0.0)


def preview_text(text: str, *, max_chars: int = MAX_PREVIEW_CHARS) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 3]}..."


def rag_payload(trace: RagQuestionTrace) -> dict[str, Any]:
    return {
        "question": trace.question,
        "answer": trace.answer,
        "sources": trace.sources,
        "cautions": trace.cautions,
        "safety_flags": trace.safety_flags,
        "warning": "Cette reponse ne remplace pas une consultation medicale.",
        "metadata": {
            "model_name": trace.model_name,
            "retriever_backend": trace.retriever_backend,
            "top_k": trace.top_k,
            "similarity_threshold": trace.similarity_threshold,
            "response_time": trace.response_time,
            "number_of_sources": trace.number_of_sources,
            "confidence": trace.confidence,
            "refused": trace.refused,
            "user_id": trace.user_id,
            "session_id": trace.session_id,
            "question_message_id": trace.question_message_id,
            "answer_message_id": trace.answer_message_id,
        },
    }


def rag_markdown(trace: RagQuestionTrace) -> str:
    source_lines = [
        f"- {source.get('title') or source.get('citation_label') or source.get('source')}"
        for source in trace.sources
    ]
    if not source_lines:
        source_lines = ["- Aucune source retenue"]

    return "\n".join(
        [
            "# Question RAG medicale",
            "",
            "## Question",
            trace.question.strip(),
            "",
            "## Reponse",
            trace.answer.strip(),
            "",
            "## Sources",
            *source_lines,
            "",
            "## Evaluation",
            f"- Confiance: {trace.confidence}",
            f"- Sources: {trace.number_of_sources}",
            f"- Refus: {trace.refused}",
            f"- Temps de reponse: {trace.response_time:.3f}s",
        ]
    )


def log_mlflow_trace(mlflow: Any, trace: RagQuestionTrace) -> None:
    start_span = getattr(mlflow, "start_span", None)
    if not callable(start_span):
        return

    span_attributes = {
        "rag.model_name": trace.model_name,
        "rag.retriever_backend": trace.retriever_backend,
        "rag.top_k": trace.top_k,
        "rag.similarity_threshold": trace.similarity_threshold,
        "rag.response_time": trace.response_time,
        "rag.number_of_sources": trace.number_of_sources,
        "rag.confidence": trace.confidence,
        "rag.refused": trace.refused,
        "rag.safety_flags": ",".join(trace.safety_flags),
    }
    with start_span(
        name="rag_question",
        span_type="CHAIN",
        attributes=span_attributes,
    ) as span:
        span.set_inputs(
            {
                "question": trace.question,
                "top_k": trace.top_k,
                "similarity_threshold": trace.similarity_threshold,
            }
        )
        span.set_outputs(
            {
                "answer": trace.answer,
                "confidence": trace.confidence,
                "refused": trace.refused,
                "sources": trace.sources,
                "cautions": trace.cautions,
                "safety_flags": trace.safety_flags,
            }
        )

        update_current_trace = getattr(mlflow, "update_current_trace", None)
        if callable(update_current_trace):
            update_current_trace(
                request_preview=preview_text(trace.question),
                response_preview=preview_text(trace.answer),
                session_id=str(trace.session_id),
                user=str(trace.user_id),
                tags={
                    "app": "medical-rag-assistant",
                    "feature": "rag",
                    "confidence": trace.confidence,
                    "refused": str(trace.refused).lower(),
                    "retriever_backend": trace.retriever_backend,
                },
                metadata={
                    "model_name": trace.model_name,
                    "question_message_id": str(trace.question_message_id),
                    "answer_message_id": str(trace.answer_message_id),
                    "number_of_sources": str(trace.number_of_sources),
                    "mlflow_client_version": getattr(mlflow, "__version__", "unknown"),
                },
            )


def log_rag_question(trace: RagQuestionTrace) -> str | None:
    if not settings.MLFLOW_TRACKING_ENABLED:
        return None

    try:
        import mlflow

        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name="rag_question") as run:
            mlflow.log_params(
                {
                    "model_name": trace.model_name,
                    "retriever_backend": trace.retriever_backend,
                    "top_k": trace.top_k,
                    "chunk_size": trace.chunk_size,
                    "similarity_threshold": trace.similarity_threshold,
                    "user_id": trace.user_id,
                    "session_id": trace.session_id,
                    "question_message_id": trace.question_message_id,
                    "answer_message_id": trace.answer_message_id,
                    "refused": trace.refused,
                }
            )
            mlflow.log_metrics(
                {
                    "response_time": trace.response_time,
                    "number_of_sources": trace.number_of_sources,
                    "confidence_score": confidence_score(trace.confidence),
                }
            )
            mlflow.log_dict(rag_payload(trace), "rag/request_response.json")
            mlflow.log_text(rag_markdown(trace), "rag/answer.md")
            mlflow.set_tags(
                {
                    "app": "medical-rag-assistant",
                    "feature": "rag",
                    "confidence": trace.confidence,
                    "refused": str(trace.refused).lower(),
                    "retriever_backend": trace.retriever_backend,
                    "question_preview": preview_text(trace.question),
                    "answer_preview": preview_text(trace.answer),
                    "tracking_backend": "mlflow",
                    "mlflow_major_version": "3",
                    "mlflow_client_version": getattr(mlflow, "__version__", "unknown"),
                }
            )
            log_mlflow_trace(mlflow, trace)
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow tracking skipped: %s", exc)
        return None
