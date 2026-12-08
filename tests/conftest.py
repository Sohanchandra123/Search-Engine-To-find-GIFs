import hashlib

import numpy as np
import pandas as pd
import pytest

from gif_search.engine import GifSearchEngine
from gif_search.index import InMemoryIndex


class HashingEmbedder:
    """Deterministic bag-of-words embedder: lets us test retrieval without a model."""

    dimension = 64

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[row, h % self.dimension] += 1.0
        return out


@pytest.fixture
def gifs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": [f"https://example.com/{i}.gif" for i in range(8)],
            "description": [
                "a cat is dancing on the table",
                "a dog runs across the park",
                "a man plays the guitar on stage",
                "a cat jumps off the sofa",
                "a woman dances in the rain",
                "a car drives fast down the road",
                "a dog catches a frisbee",
                "a band plays music at a concert",
            ],
        }
    )


@pytest.fixture
def engine(gifs) -> GifSearchEngine:
    embedder = HashingEmbedder()
    eng = GifSearchEngine(embedder, InMemoryIndex(embedder.dimension))
    eng.index_dataframe(gifs, batch_size=3)
    return eng
