import sys
from types import SimpleNamespace

from app.core.config import settings
from app.evaluation.mlflow_tracker import RagQuestionTrace, log_rag_question


class FakeRun:
    def __init__(self) -> None:
        self.info = SimpleNamespace(run_id="run-123")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeSpan:
    def __init__(self) -> None:
        self.inputs = None
        self.outputs = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def set_inputs(self, inputs: dict) -> None:
        self.inputs = inputs

    def set_outputs(self, outputs: dict) -> None:
        self.outputs = outputs


class FakeMlflow:
    __version__ = "3.13.0"

    def __init__(self) -> None:
        self.tracking_uri = None
        self.experiment_name = None
        self.params = {}
        self.metrics = {}
        self.tags = {}
        self.dict_artifacts = {}
        self.text_artifacts = {}
        self.span = None
        self.trace_updates = []

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def start_run(self, run_name: str):
        assert run_name == "rag_question"
        return FakeRun()

    def log_params(self, params: dict) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: dict) -> None:
        self.metrics.update(metrics)

    def log_dict(self, dictionary: dict, artifact_file: str) -> None:
        self.dict_artifacts[artifact_file] = dictionary

    def log_text(self, text: str, artifact_file: str) -> None:
        self.text_artifacts[artifact_file] = text

    def set_tags(self, tags: dict) -> None:
        self.tags.update(tags)

    def start_span(self, name: str, span_type: str, attributes: dict):
        assert name == "rag_question"
        assert span_type == "CHAIN"
        assert attributes["rag.number_of_sources"] == 2
        self.span = FakeSpan()
        return self.span

    def update_current_trace(self, **kwargs) -> None:
        self.trace_updates.append(kwargs)


def test_log_rag_question_uses_mlflow_3_tracking_tags(monkeypatch) -> None:
    fake_mlflow = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_ENABLED", True)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_NAME", "medical-rag")

    run_id = log_rag_question(
        RagQuestionTrace(
            question="Quels sont les symptomes de la grippe ?",
            answer="La grippe peut provoquer de la fievre et des courbatures.",
            model_name="llama3.2:3b",
            retriever_backend="wikipedia",
            top_k=3,
            chunk_size=1200,
            similarity_threshold=0.2,
            response_time=1.25,
            number_of_sources=2,
            confidence="moyen",
            sources=[
                {
                    "title": "Grippe",
                    "source_url": "https://fr.wikipedia.org/wiki/Grippe",
                }
            ],
            cautions=["Consultez un professionnel de sante si besoin."],
            safety_flags=[],
            user_id=1,
            session_id=2,
            question_message_id=3,
            answer_message_id=4,
            refused=False,
        )
    )

    assert run_id == "run-123"
    assert fake_mlflow.tracking_uri == "http://mlflow:5000"
    assert fake_mlflow.experiment_name == "medical-rag"
    assert fake_mlflow.params["model_name"] == "llama3.2:3b"
    assert fake_mlflow.params["retriever_backend"] == "wikipedia"
    assert fake_mlflow.metrics["number_of_sources"] == 2
    assert fake_mlflow.dict_artifacts["rag/request_response.json"]["question"].startswith(
        "Quels sont"
    )
    assert "La grippe" in fake_mlflow.text_artifacts["rag/answer.md"]
    assert fake_mlflow.span is not None
    assert fake_mlflow.span.inputs["question"].startswith("Quels sont")
    assert fake_mlflow.span.outputs["confidence"] == "moyen"
    assert fake_mlflow.trace_updates[0]["session_id"] == "2"
    assert fake_mlflow.trace_updates[0]["request_preview"].startswith("Quels sont")
    assert fake_mlflow.tags["mlflow_major_version"] == "3"
    assert fake_mlflow.tags["mlflow_client_version"] == "3.13.0"
