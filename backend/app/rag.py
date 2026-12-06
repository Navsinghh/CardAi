"""Policy retrieval: one chunk per policy section, stored in Milvus, searched two ways and fused.

- dense: Ollama embeddings (meaning: "charged extra abroad" finds the foreign-currency markup)
- sparse: BM25, computed by Milvus itself from the text (exact words: "POL-FEE-007", "Signature")
- the two result lists are merged with Reciprocal Rank Fusion (RRF), done by Milvus at query time
- top-p, not a fixed top k: the best sections are kept until their share of the (sharpened) score
  adds up to SEARCH_TOP_P

Ingestion is separate (`python -m app.ingest`). The API only ingests on startup when the
collection does not exist yet.
"""

import math
import re
from functools import cache
from itertools import pairwise

from langchain_core.documents import Document
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings
from pymilvus import MilvusClient

from app.config import settings


def load_sections() -> list[dict]:
    """Each policy document's `## ` sections: the corpus's own structure, and the unit a citation names."""
    sections = []
    for path in sorted(settings.corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id = re.search(r"Document ID:\s*([A-Z]+-[A-Z]+-\d+)", text).group(1)
        doc_title = text.splitlines()[0].lstrip("# ").strip()
        parts = text.split("\n## ")
        # Drafts and informal notes are kept for context but labelled as not policy.
        authoritative = not re.search(r"DRAFT|Not policy", parts[0], re.IGNORECASE)
        for i, part in enumerate(parts):
            if i == 0 and len(parts) > 1 and len(part.splitlines()) <= 3:
                continue  # just the title and id line; the sections carry the content
            # A section's title is its heading; a whole-document chunk takes the document's title.
            title = part.splitlines()[0].lstrip("# ").strip()
            sections.append(
                {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section": title,
                    "authoritative": authoritative,
                    "text": part if i == 0 else "## " + part,
                }
            )
    return sections


# ---------------------------------------------------------------- semantic chunking
# Structure-aware: section boundaries are kept (a citation names a section), and within a section the
# text is cut where its meaning shifts. The pieces are sentences, list items and table rows; each is
# embedded, and a chunk ends where the cosine distance to the next piece is in the top
# (100 - SEMANTIC_BREAKPOINT_PERCENTILE)% of the section's distances, once it has SEMANTIC_MIN_WORDS.
# Every chunk starts with "<document> > <section>", so a fragment keeps its context.
TABLE_RULE = re.compile(r"\|[\s|:-]+\|")


def pieces(text: str) -> list[str]:
    """A section's sentences, list items and table rows (its heading lines dropped)."""
    out, paragraph = [], []

    def flush():
        if paragraph:
            out.extend(p for p in re.split(r"(?<=[.!?])\s+", " ".join(paragraph)) if p)
            paragraph.clear()

    for line in (raw.strip() for raw in text.splitlines()):
        if not line or line.startswith(("#", "Document ID:")) or TABLE_RULE.fullmatch(line):
            flush()
        elif line.startswith(("- ", "* ", "|")) or re.match(r"\d+\.\s", line):
            flush()
            out.append(line)
        else:
            paragraph.append(line)  # wrapped lines of one paragraph
    flush()
    return out


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * q / 100))]


def words(group: list[str]) -> int:
    return sum(len(u.split()) for u in group)


def semantic_groups(units: list[str], vectors: list[list[float]]) -> list[list[str]]:
    """Group consecutive pieces, cutting where the meaning shifts most (see above)."""
    if len(units) < 3:
        return [units]
    distances = [cosine_distance(a, b) for a, b in pairwise(vectors)]
    cut = percentile(distances, settings.semantic_breakpoint_percentile)
    groups = [[units[0]]]
    for unit, distance in zip(units[1:], distances):
        if distance >= cut and words(groups[-1]) >= settings.semantic_min_words:
            groups.append([unit])
        else:
            groups[-1].append(unit)
    if len(groups) > 1 and words(groups[-1]) < settings.semantic_min_words:
        tail = groups.pop()
        groups[-1] += tail  # a short tail joins the chunk before it
    return groups


def load_chunks() -> list[Document]:
    """The corpus as chunks for the vector store: one per section (CHUNKING=section), or semantic
    chunks within each section (CHUNKING=semantic). Metadata is the section's either way."""
    sections = load_sections()

    def chunk(section: dict, content: str) -> Document:
        meta = {k: section[k] for k in ("doc_id", "section", "authoritative")}
        return Document(page_content=content, metadata=meta)

    if settings.chunking == "section":
        return [chunk(s, s["text"]) for s in sections]
    units = [pieces(s["text"]) for s in sections]
    flat = [u for us in units for u in us]
    vectors = iter(embeddings().embed_documents(flat))  # one batch for the whole corpus
    chunks = []
    for section, us in zip(sections, units):
        header = section["doc_title"] + (
            "" if section["section"] == section["doc_title"] else f" > {section['section']}"
        )
        for group in semantic_groups(us, [next(vectors) for _ in us]):
            chunks.append(chunk(section, header + "\n" + "\n".join(group)))
    return chunks


def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)


VECTOR_FIELDS = ["dense", "sparse"]  # dense = embedding_function, sparse = BM25 built-in function


def collection_name() -> str:
    """One collection per chunking strategy, so switching CHUNKING ingests into its own collection."""
    return settings.milvus_collection + ("" if settings.chunking == "section" else f"_{settings.chunking}")


def store_args() -> dict:
    return {
        "collection_name": collection_name(),
        "connection_args": {"uri": settings.milvus_uri},
        "builtin_function": BM25BuiltInFunction(),  # text -> BM25 sparse vector, inside Milvus
        "vector_field": VECTOR_FIELDS,
    }


def ingest() -> int:
    """(Re)build the collection from the corpus. Returns the number of sections stored."""
    chunks = load_chunks()
    Milvus.from_documents(chunks, embeddings(), drop_old=True, auto_id=True, **store_args())
    vector_store.cache_clear()
    return len(chunks)


def ensure_ingested() -> None:
    """Ingest on first start, or when the collection predates hybrid search (no sparse field)."""
    client = MilvusClient(uri=settings.milvus_uri)
    if client.has_collection(collection_name()):
        fields = {f["name"] for f in client.describe_collection(collection_name())["fields"]}
        if set(VECTOR_FIELDS) <= fields:
            return
    ingest()


@cache
def vector_store() -> Milvus:
    return Milvus(embeddings(), **store_args())


def top_p(scored: list[tuple[Document, float]]) -> list[Document]:
    """Nucleus (top-p) selection over the fused scores, instead of a fixed top k.

    RRF scores are nearly flat (about 1/61 for rank 1 in one list, 2/61 in both), so they are rescaled
    by (rrf_k + 1) and sharpened with a softmax at SEARCH_TEMPERATURE. Then the smallest set of
    best-ranked sections whose probability adds up to SEARCH_TOP_P is kept, at most SEARCH_MAX_K.
    A query that clearly matches keeps few sections; a vague one (a flat distribution) keeps more."""
    if not scored:
        return []
    scaled = [score * (settings.rrf_k + 1) / settings.search_temperature for _, score in scored]
    top = max(scaled)
    weights = [math.exp(x - top) for x in scaled]  # minus the max: numerically stable softmax
    total = sum(weights)
    kept, mass = [], 0.0
    for (doc, _), w in sorted(zip(scored, weights), key=lambda pair: -pair[1]):
        kept.append(doc)
        mass += w / total
        if mass >= settings.search_top_p or len(kept) == settings.search_max_k:
            break
    return kept


def search(query: str) -> list[Document]:
    """Hybrid search: candidates from dense and from BM25, fused with RRF, then cut by top-p."""
    scored = vector_store().similarity_search_with_score(
        query,
        k=2 * settings.search_fetch_k,  # every fused candidate, with its score
        fetch_k=settings.search_fetch_k,
        ranker_type="rrf",
        ranker_params={"k": settings.rrf_k},
    )
    return top_p(scored)
