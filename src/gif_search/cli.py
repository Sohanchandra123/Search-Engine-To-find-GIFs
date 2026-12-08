"""Command-line interface.

    gif-search build --limit 20000          # embed the dataset into data/index.npz
    gif-search query "cat dancing"          # search from the terminal
    gif-search serve                        # web UI + API on http://localhost:8000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from gif_search.dataset import load_tgif
from gif_search.embedder import DEFAULT_MODEL, SentenceTransformerEmbedder
from gif_search.engine import GifSearchEngine
from gif_search.index import InMemoryIndex, PineconeIndex

logger = logging.getLogger("gif_search")


def _engine(args: argparse.Namespace, build: bool = False) -> GifSearchEngine:
    embedder = SentenceTransformerEmbedder(args.model)
    if args.backend == "pinecone":
        index = PineconeIndex(args.pinecone_index, embedder.dimension)
    elif build or not args.index_path.exists():
        index = InMemoryIndex(embedder.dimension)
    else:
        index = InMemoryIndex.load(args.index_path)
    return GifSearchEngine(embedder, index)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gif-search", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=["memory", "pinecone"], default="memory")
    parser.add_argument("--index-path", type=Path, default=Path("data/index.npz"))
    parser.add_argument("--pinecone-index", default="gif-search")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="embed the TGIF dataset and build the index")
    b.add_argument("--limit", type=int, default=None, help="index only the first N GIFs")
    b.add_argument("--batch-size", type=int, default=64)

    q = sub.add_parser("query", help="search from the terminal")
    q.add_argument("text")
    q.add_argument("-k", type=int, default=10)

    s = sub.add_parser("serve", help="run the web UI and JSON API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command == "build":
        engine = _engine(args, build=True)
        engine.index_dataframe(load_tgif(limit=args.limit), batch_size=args.batch_size)
        if isinstance(engine.index, InMemoryIndex):
            args.index_path.parent.mkdir(parents=True, exist_ok=True)
            engine.index.save(args.index_path)
            logger.info("Saved index to %s", args.index_path)
    elif args.command == "query":
        for r in _engine(args).search(args.text, top_k=args.k):
            print(f"{r.score:.3f}  {r.description}\n       {r.url}")
    else:
        import uvicorn

        from gif_search.api import create_app

        uvicorn.run(create_app(_engine(args)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
