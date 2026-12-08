import pytest

from gif_search.engine import ClusteredSearch


def test_search_returns_most_relevant_first(engine):
    results = engine.search("cat dancing", top_k=3)
    assert results[0].description == "a cat is dancing on the table"
    assert results[0].url == "https://example.com/0.gif"
    assert results[0].score >= results[1].score >= results[2].score


def test_all_rows_indexed_across_batches(engine):
    assert len(engine.index) == 8


def test_empty_query_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("   ")


def test_clustered_search_finds_exact_match(engine):
    clustered = ClusteredSearch(engine.index, n_clusters=3)
    vector = engine.embedder.encode(["a dog catches a frisbee"])[0]
    top = clustered.query(vector, top_k=1)[0]
    assert top.metadata["description"] == "a dog catches a frisbee"
    assert top.score == pytest.approx(1.0)


def test_clustered_search_needs_enough_vectors(engine):
    with pytest.raises(ValueError):
        ClusteredSearch(engine.index, n_clusters=50)
