"""Vector index backends: an in-memory NumPy index and Pinecone."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Match:
    id: str
    score: float
    metadata: dict


class VectorIndex(Protocol):
    def upsert(self, ids: list[str], vectors: np.ndarray, metadata: list[dict]) -> None: ...

    def query(self, vector: np.ndarray, top_k: int) -> list[Match]: ...

    def __len__(self) -> int: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


class InMemoryIndex:
    """Exact cosine-similarity search with NumPy. Persistable to ``.npz``."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.ids: list[str] = []
        self.metadata: list[dict] = []
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def upsert(self, ids: list[str], vectors: np.ndarray, metadata: list[dict]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"expected dimension {self.dimension}, got {vectors.shape[1]}")
        positions = {id_: i for i, id_ in enumerate(self.ids)}
        new_rows, new_ids, new_meta = [], [], []
        for id_, vec, meta in zip(ids, _normalise(vectors), metadata, strict=True):
            if id_ in positions:  # update in place
                self.vectors[positions[id_]] = vec
                self.metadata[positions[id_]] = meta
            else:
                new_rows.append(vec)
                new_ids.append(id_)
                new_meta.append(meta)
        if new_rows:
            self.vectors = np.vstack([self.vectors, np.stack(new_rows)])
            self.ids += new_ids
            self.metadata += new_meta

    def query(self, vector: np.ndarray, top_k: int) -> list[Match]:
        if not self.ids:
            return []
        scores = self.vectors @ _normalise(np.asarray(vector, dtype=np.float32))
        k = min(top_k, len(scores))
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best])]
        return [Match(self.ids[i], float(scores[i]), self.metadata[i]) for i in best]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            vectors=self.vectors,
            ids=np.array(self.ids, dtype=object),
            metadata=np.array(self.metadata, dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> InMemoryIndex:
        data = np.load(path, allow_pickle=True)
        index = cls(data["vectors"].shape[1])
        index.vectors = data["vectors"]
        index.ids = data["ids"].tolist()
        index.metadata = data["metadata"].tolist()
        return index


class PineconeIndex:
    """Managed vector database backend (Pinecone serverless)."""

    def __init__(
        self,
        name: str,
        dimension: int,
        api_key: str | None = None,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        from pinecone import Pinecone, ServerlessSpec

        api_key = api_key or os.environ["PINECONE_API_KEY"]
        client = Pinecone(api_key=api_key)
        if name not in client.list_indexes().names():
            client.create_index(
                name=name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
        self._index = client.Index(name)

    def __len__(self) -> int:
        return int(self._index.describe_index_stats()["total_vector_count"])

    def upsert(self, ids: list[str], vectors: np.ndarray, metadata: list[dict]) -> None:
        rows = zip(ids, np.asarray(vectors).tolist(), metadata, strict=True)
        self._index.upsert(vectors=list(rows))

    def query(self, vector: np.ndarray, top_k: int) -> list[Match]:
        res = self._index.query(
            vector=np.asarray(vector).tolist(), top_k=top_k, include_metadata=True
        )
        return [Match(m["id"], float(m["score"]), dict(m["metadata"])) for m in res["matches"]]
