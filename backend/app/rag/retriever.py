from app.core.config import settings
from app.rag.mdwiki import MDWikiRetriever
from app.rag.vectorstore import ChromaVectorStore, VectorSearchResult


def search_top_k(
    query: str,
    *,
    top_k: int = 5,
    min_similarity: float = settings.RAG_MIN_SIMILARITY,
) -> list[VectorSearchResult]:
    if settings.RAG_RETRIEVER_BACKEND.lower() == "wikipedia":
        return MDWikiRetriever(top_k_results=top_k).search(query, top_k=top_k)

    store = ChromaVectorStore()
    return store.search(query, top_k=top_k, min_similarity=min_similarity)
