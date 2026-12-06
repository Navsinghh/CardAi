"""Rebuild the Milvus policy collection after the corpus changes:  uv run python -m app.ingest"""

from app.config import settings
from app.rag import ingest

if __name__ == "__main__":
    n = ingest()
    print(
        f"Stored {n} sections from {settings.corpus_dir} in Milvus collection '{settings.milvus_collection}'"
    )
