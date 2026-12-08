import numpy as np
import pytest

from gif_search.index import InMemoryIndex


def test_query_ranks_by_cosine_similarity():
    index = InMemoryIndex(3)
    index.upsert(
        ["x", "y", "xy"],
        np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float),
        [{"n": "x"}, {"n": "y"}, {"n": "xy"}],
    )
    matches = index.query(np.array([1.0, 0.1, 0.0]), top_k=2)
    assert [m.id for m in matches] == ["x", "xy"]
    assert matches[0].score == pytest.approx(0.995, abs=1e-3)


def test_upsert_updates_existing_ids():
    index = InMemoryIndex(2)
    index.upsert(["a"], np.array([[1.0, 0.0]]), [{"v": 1}])
    index.upsert(["a"], np.array([[0.0, 1.0]]), [{"v": 2}])
    assert len(index) == 1
    assert index.query(np.array([0.0, 1.0]), 1)[0].metadata == {"v": 2}


def test_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError, match="dimension"):
        InMemoryIndex(4).upsert(["a"], np.ones((1, 3)), [{}])


def test_empty_index_returns_nothing():
    assert InMemoryIndex(2).query(np.ones(2), 5) == []


def test_save_and_load(tmp_path):
    index = InMemoryIndex(2)
    index.upsert(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]), [{"k": 1}, {"k": 2}])
    path = tmp_path / "index.npz"
    index.save(path)
    loaded = InMemoryIndex.load(path)
    assert loaded.ids == ["a", "b"]
    assert loaded.query(np.array([0.0, 1.0]), 1)[0].metadata == {"k": 2}
