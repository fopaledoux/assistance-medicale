from app.rag.mdwiki import MDWikiRetriever, generate_mdwiki_answer
from app.rag.vectorstore import VectorSearchResult


class FakeDocument:
    page_content = "La tuberculose est une maladie infectieuse causee par une bacterie."
    metadata = {
        "title": "Tuberculose",
        "source": "https://fr.wikipedia.org/wiki/Tuberculose",
        "summary": "Article encyclopedique sur la tuberculose.",
    }


class FakeRetriever:
    def invoke(self, query: str):
        assert query == "tuberculose"
        return [FakeDocument()]


class FakeCorrectedRetriever:
    def invoke(self, query: str):
        assert query == "tuberculose"
        return [FakeDocument()]


class FakeNonMedicalDocument:
    page_content = "Paris est la capitale de la France et une grande destination touristique."
    metadata = {
        "title": "Paris",
        "source": "https://fr.wikipedia.org/wiki/Paris",
        "summary": "Article encyclopedique sur une ville.",
        "categories": "Ville Capitale Tourisme",
    }


class FakeNonMedicalRetriever:
    def invoke(self, query: str):
        assert query == "paris"
        return [FakeNonMedicalDocument()]


def test_mdwiki_retriever_converts_wikipedia_documents_to_sources() -> None:
    retriever = MDWikiRetriever(retriever=FakeRetriever())

    results = retriever.search("tuberculose", top_k=1)

    assert len(results) == 1
    assert results[0].metadata["title"] == "Tuberculose"
    assert results[0].metadata["source"] == "Wikipedia"
    assert results[0].metadata["document_type"] == "wikipedia"
    assert results[0].metadata["source_url"] == "https://fr.wikipedia.org/wiki/Tuberculose"


def test_mdwiki_retriever_corrects_medical_typos_before_search() -> None:
    retriever = MDWikiRetriever(retriever=FakeCorrectedRetriever())

    results = retriever.search("tuberculosee", top_k=1)

    assert len(results) == 1
    assert results[0].metadata["original_query"] == "tuberculosee"
    assert results[0].metadata["query_used"] == "tuberculose"
    assert results[0].metadata["query_was_corrected"] is True


def test_mdwiki_retriever_keeps_only_medical_sources() -> None:
    retriever = MDWikiRetriever(retriever=FakeNonMedicalRetriever())

    results = retriever.search("paris", top_k=1)

    assert results == []


def test_generate_mdwiki_answer_uses_lcel_prompt() -> None:
    source = VectorSearchResult(
        id="wikipedia:tuberculose:1",
        text="La tuberculose est une maladie infectieuse.",
        similarity=0.8,
        metadata={
            "title": "Tuberculose",
            "source": "Wikipedia",
            "source_url": "https://fr.wikipedia.org/wiki/Tuberculose",
        },
        citation={"label": "Tuberculose (Wikipedia)"},
    )

    def fake_llm(prompt) -> str:
        rendered = prompt.to_string()
        assert "Articles de reference" in rendered
        assert "Tuberculose" in rendered
        return "Selon [S1], la tuberculose est une maladie infectieuse."

    answer = generate_mdwiki_answer(
        question="Qu'est-ce que la tuberculose ?",
        sources=[source],
        safety_cautions=[],
        llm=fake_llm,
    )

    assert answer.startswith("Selon [S1]")
