from app.core.config import settings
from app.rag import embeddings
from app.rag.embeddings import EmbeddingModelInfo, LightweightHashingEmbeddings


def test_get_embedding_model_selects_hashing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "hashing-mvp-384")
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 32)

    model = embeddings.get_embedding_model()

    assert isinstance(model, LightweightHashingEmbeddings)
    assert model.info == EmbeddingModelInfo(name="hashing-mvp-384", dimensions=32)


def test_get_embedding_model_selects_biobert(monkeypatch) -> None:
    class FakeBioBertEmbeddings:
        def __init__(self) -> None:
            self.info = EmbeddingModelInfo(name="fake-biobert", dimensions=768)

    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "biobert")
    monkeypatch.setattr(embeddings, "BioBertEmbeddings", FakeBioBertEmbeddings)

    model = embeddings.get_embedding_model()

    assert isinstance(model, FakeBioBertEmbeddings)
    assert model.info == EmbeddingModelInfo(name="fake-biobert", dimensions=768)
