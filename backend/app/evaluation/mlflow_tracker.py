from dataclasses import dataclass
import logging

from app.core.config import settings
from app.safety.medical_guardrails import (
    CONFIDENCE_HIGH,
    CONFIDENCE_INSUFFICIENT,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
)


logger = logging.getLogger(__name__)


CONFIDENCE_SCORE_BY_LABEL = {
    CONFIDENCE_HIGH: 1.0,
    CONFIDENCE_MEDIUM: 0.66,
    CONFIDENCE_LOW: 0.33,
    CONFIDENCE_INSUFFICIENT: 0.0,
}


@dataclass(frozen=True)
class RagQuestionTrace:
    model_name: str
    top_k: int
    chunk_size: int
    similarity_threshold: float
    response_time: float
    number_of_sources: int
    confidence: str
    user_id: int
    session_id: int
    question_message_id: int
    answer_message_id: int
    refused: bool


def confidence_score(confidence: str) -> float:
    return CONFIDENCE_SCORE_BY_LABEL.get(confidence, 0.0)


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
            mlflow.set_tag("confidence", trace.confidence)
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow tracking skipped: %s", exc)
        return None
