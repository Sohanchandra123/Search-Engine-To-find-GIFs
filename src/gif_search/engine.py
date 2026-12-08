"""Indexing and search orchestration."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from gif_search.embedder import Embedder
from gif_search.index import InMemoryIndex, Match, VectorIndex, _normalise

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    url: str
    description: str
    score: float

    @classmethod
    def from_match(cls, match: Match) -> SearchResult:
        return cls(match.metadata["url"], match.metadata["description"], round(match.score, 4))


def _batches(df: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    for start in range(0, len(df), size):
        yield df.iloc[start : start + size]


class GifSearchEngine:
    def __init__(self, embedder: Embedder, index: VectorIndex) -> None:
        self.embedder = embedder
        self.index = index

    def index_dataframe(self, df: pd.DataFrame, batch_size: int = 64) -> int:
        """Embed ``description`` and upsert ``(id, vector, {url, description})``."""
        total = 0
        for batch in _batches(df, batch_size):
            vectors = self.embedder.encode(batch["description"].tolist())
            ids = [str(i) for i in batch.index]
            meta = batch[["url", "description"]].to_dict(orient="records")
            self.index.upsert(ids, vectors, meta)
            total += len(batch)
        logger.info("Indexed %d GIFs", total)
        return total

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        vector = self.embedder.encode([query])[0]
        return [SearchResult.from_match(m) for m in self.index.query(vector, top_k)]


class ClusteredSearch:
    """Two-stage retrieval: route the query to the nearest k-means cluster, then
    rank only that cluster's members. This trades a little recall for much
    less work per query on large collections (an IVF-style approach).
    """

    def __init__(self, index: InMemoryIndex, n_clusters: int = 10, seed: int = 42) -> None:
        if len(index) < n_clusters:
            raise ValueError("need at least as many vectors as clusters")
        self.index = index
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
        self.labels = self.kmeans.fit_predict(index.vectors)

    def query(self, vector: np.ndarray, top_k: int) -> list[Match]:
        vector = _normalise(np.asarray(vector, dtype=np.float32))
        cluster = int(self.kmeans.predict(vector[None, :])[0])
        members = np.flatnonzero(self.labels == cluster)
        scores = self.index.vectors[members] @ vector
        order = members[np.argsort(-scores)][:top_k]
        return [
            Match(self.index.ids[i], float(self.index.vectors[i] @ vector), self.index.metadata[i])
            for i in order
        ]
