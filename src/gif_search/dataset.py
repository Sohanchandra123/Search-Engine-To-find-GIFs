"""TGIF dataset loading (https://github.com/raingo/TGIF-Release)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

TGIF_ZIP = "https://github.com/raingo/TGIF-Release/archive/refs/heads/master.zip"
TSV_PATH = "TGIF-Release-master/data/tgif-v1.0.tsv"


def load_tgif(cache: str | Path = "data/tgif-v1.0.tsv", limit: int | None = None) -> pd.DataFrame:
    """Return a DataFrame with ``url`` and ``description`` columns (~125k rows)."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(TGIF_ZIP, timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            cache.write_bytes(zf.read(TSV_PATH))
    df = pd.read_csv(cache, sep="\t", names=["url", "description"], nrows=limit)
    return df.dropna().drop_duplicates(subset="url").reset_index(drop=True)
