"""FastAPI service: JSON search endpoint plus a minimal HTML front end."""

from __future__ import annotations

from dataclasses import asdict
from html import escape

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from gif_search import __version__
from gif_search.engine import GifSearchEngine

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GIF Search</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#0f1115;color:#e7e9ee}}
main{{max-width:1100px;margin:auto;padding:2rem}}
form{{display:flex;gap:.5rem;margin-bottom:1.5rem}}
input{{flex:1;padding:.8rem 1rem;border-radius:10px;border:1px solid #2a2f3a;
background:#171a21;color:inherit;font-size:1rem}}
button{{padding:.8rem 1.4rem;border:0;border-radius:10px;background:#7c5cff;color:#fff;
font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:1rem}}
figure{{margin:0;background:#171a21;border-radius:12px;overflow:hidden}}
img{{width:100%;height:180px;object-fit:cover;display:block}}
figcaption{{padding:.6rem .75rem;font-size:.8rem;color:#a3a9b7}}
</style></head><body><main><h1>🔎 Semantic GIF Search</h1>
<form><input name="q" value="{q}" placeholder="e.g. a cat dancing" autofocus>
<button>Search</button></form><div class="grid">{cards}</div></main></body></html>"""


def create_app(engine: GifSearchEngine) -> FastAPI:
    app = FastAPI(title="GIF Search", version=__version__)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "indexed": len(engine.index)}

    @app.get("/search")
    def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=50)):
        try:
            results = engine.search(q, top_k=k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"query": q, "results": [asdict(r) for r in results]}

    @app.get("/", response_class=HTMLResponse)
    def home(q: str = "") -> str:
        cards = ""
        if q.strip():
            for r in engine.search(q, top_k=12):
                cards += (
                    f'<figure><img loading="lazy" src="{escape(r.url)}" '
                    f'alt="{escape(r.description)}">'
                    f"<figcaption>{escape(r.description)} · {r.score:.2f}</figcaption></figure>"
                )
        return PAGE.format(q=escape(q), cards=cards)

    return app
