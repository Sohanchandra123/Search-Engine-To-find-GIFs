# Semantic GIF Search Engine

![CI](https://github.com/Sohanchandra123/Search-Engine-To-find-GIFs/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-MiniLM-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pinecone](https://img.shields.io/badge/Vector%20DB-Pinecone-000)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Search **~100k animated GIFs with plain English**: *"a cat dancing"*, *"someone falling off a skateboard"*. Instead of keyword matching, queries and GIF descriptions are embedded into the same 384-dimensional semantic space with a transformer model, so results match **meaning, not exact words**.

Originally built as an Information Retrieval course project. It has since been refactored into a modular, tested package with a web UI, a REST API and pluggable vector-store backends.

---

## How it works

```
 Indexing (offline)                                       Querying (online)
 ─────────────────                                        ─────────────────
 TGIF dataset (url, description)                          "cat dancing"
        │                                                       │
        ▼                                                       ▼
 all-MiniLM-L6-v2 encoder ──► 384-d unit vectors        same encoder ──► query vector
        │  (batched, GPU if available)                          │
        ▼                                                       ▼
 Vector index  ◄──────────── cosine similarity top-k ───────────┘
 (in-memory NumPy  or  Pinecone serverless)                     │
                                                                ▼
                                                  ranked GIF URLs + scores → UI / JSON
```

**Dataset:** [TGIF (Tumblr GIF)](https://github.com/raingo/TGIF-Release), with ~100k GIFs and a crowd-sourced natural-language description for each.

## Features

- **Dense retrieval** with Sentence-Transformers (`all-MiniLM-L6-v2`) and normalised embeddings for cosine similarity.
- **Pluggable vector stores** behind one `VectorIndex` protocol:
  - `InMemoryIndex`: exact NumPy search, persisted to `.npz`, with zero infrastructure.
  - `PineconeIndex`: managed, horizontally scalable vector database.
- **Cluster-routed search** (`ClusteredSearch`): k-means partitions the embedding space, and each query is routed to its nearest cluster, then ranked within it. This is an IVF-style speed/recall trade-off explored in the original project.
- **FastAPI service** with a dark-mode web UI, a `/search` JSON endpoint with validated parameters, and `/health`.
- **CLI**: `gif-search build | query | serve`.
- **Tests that need no GPU or network**: a deterministic hashing embedder stands in for the transformer.

## Quick start

```bash
git clone https://github.com/Sohanchandra123/Search-Engine-To-find-GIFs.git
cd Search-Engine-To-find-GIFs
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev]"

gif-search build --limit 20000        # download TGIF, embed, save data/index.npz
gif-search query "a cat dancing"      # results in the terminal
gif-search serve                      # open http://localhost:8000
```

Use Pinecone instead of the local index:

```bash
pip install -e ".[ml,pinecone]"
cp .env.example .env && export $(cat .env)     # PINECONE_API_KEY=...
gif-search --backend pinecone build
gif-search --backend pinecone serve
```

### API

```http
GET /search?q=dog%20catching%20frisbee&k=5
```

Example response shape:

```json
{
  "query": "dog catching frisbee",
  "results": [
    {"url": "https://…/tumblr_….gif", "description": "a dog jumps and catches a frisbee", "score": 0.83}
  ]
}
```

## Project structure

```
.
├── src/gif_search/
│   ├── embedder.py   # Embedder protocol + Sentence-Transformers implementation
│   ├── index.py      # VectorIndex protocol, InMemoryIndex, PineconeIndex
│   ├── engine.py     # batching/indexing, search, k-means ClusteredSearch
│   ├── dataset.py    # TGIF download + cleaning
│   ├── api.py        # FastAPI app + HTML UI
│   └── cli.py        # build / query / serve
├── tests/            # pytest suite (index, engine, API)
├── notebooks/        # original Colab exploration
└── .github/workflows/ci.yml
```

## Design notes

- **Why MiniLM?** It is about 5× faster than larger sentence encoders with competitive semantic-similarity quality, and 384-d vectors keep the index small (~150 MB for 100k GIFs as float32).
- **Why a protocol for the index?** Local development and tests run on the NumPy backend, and production can switch to a managed vector DB without touching the search logic.
- **Security:** the original notebook had a hard-coded Pinecone key. Credentials now come only from the environment.

## License

[MIT](LICENSE) © Sohan Chandra
