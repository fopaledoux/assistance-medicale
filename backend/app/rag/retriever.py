from app.core.config import settings
from app.rag.mdwiki import MDWikiRetriever
from app.rag.query_correction import correct_medical_query, normalize_for_match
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
    corrected_query = correct_medical_query(query)
    results = store.search(corrected_query, top_k=top_k, min_similarity=min_similarity)
    if results or normalize_for_match(corrected_query) == normalize_for_match(query):
        return results
    return store.search(query, top_k=top_k, min_similarity=min_similarity)
