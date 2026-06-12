import httpx

from app.rag.scholar import GoogleScholarRetriever, correct_medical_query


def scholar_client_with_result(expected_query: str = "grippe") -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["engine"] == "google_scholar"
        assert request.url.params["q"] == expected_query
        return httpx.Response(
            200,
            json={
                "organic_results": [
                    {
                        "result_id": "abc123",
                        "title": "Clinical features of influenza infection",
                        "link": "https://example.org/influenza-study",
                        "snippet": (
                            "Influenza is an infectious virus disease with fever, "
                            "cough, fatigue and respiratory symptoms."
                        ),
                        "publication_info": {
                            "summary": "A Dupont, B Martin - Journal medical, 2024"
                        },
                        "inline_links": {"cited_by": {"total": 12}},
                    }
                ]
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_google_scholar_retriever_returns_scientific_sources() -> None:
    retriever = GoogleScholarRetriever(
        api_key="test-key",
        client=scholar_client_with_result(),
        medical_only=True,
    )

    results = retriever.search("grippe", top_k=1)

    assert len(results) == 1
    assert results[0].metadata["source"] == "Google Scholar"
    assert results[0].metadata["document_type"] == "google_scholar"
    assert results[0].metadata["source_url"] == "https://example.org/influenza-study"
    assert results[0].metadata["cited_by_total"] == 12
    assert results[0].metadata["query_used"] == "grippe"


def test_google_scholar_retriever_corrects_medical_typos_before_search() -> None:
    retriever = GoogleScholarRetriever(
        api_key="test-key",
        client=scholar_client_with_result(expected_query="grippe"),
        medical_only=True,
    )

    results = retriever.search("grpe", top_k=1)

    assert len(results) == 1
    assert results[0].metadata["original_query"] == "grpe"
    assert results[0].metadata["query_used"] == "grippe"
    assert results[0].metadata["query_was_corrected"] is True


def test_correct_medical_query_normalizes_common_errors() -> None:
    assert correct_medical_query("symtomes grippee") == "symptomes grippe"
    assert correct_medical_query("douleur toracique") == "douleur thoracique"


def test_google_scholar_retriever_skips_when_no_api_key() -> None:
    retriever = GoogleScholarRetriever(api_key="", enabled=True)

    assert retriever.search("grippe", top_k=1) == []
