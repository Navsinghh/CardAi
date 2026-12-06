"""Retrieval benchmark, no LLM: for every eval case with grounding_docs, does search_policy's retrieval
return those documents, and how much else does it return?

    CHUNKING=section  uv run python -m app.retrieval_eval
    CHUNKING=semantic uv run python -m app.retrieval_eval

Per case: recall = share of the grounding documents retrieved; precision = share of retrieved chunks
from a grounding document; words = text the agent must read. Reported as means over the cases."""

import csv
import re

from app import rag
from app.config import settings


def main() -> None:
    rag.ensure_ingested()
    with open(settings.corpus_dir.parent / "eval_seed.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["grounding_docs"].strip()]
    recall = precision = words = full = 0.0
    misses = []
    for r in rows:
        want = set(re.findall(r"POL-[A-Z]+-\d+", r["grounding_docs"]))
        if not want:
            continue
        docs = rag.search(r["question"])
        got = [d.metadata["doc_id"] for d in docs]
        hit = want & set(got)
        recall += len(hit) / len(want)
        full += hit == want
        precision += sum(g in want for g in got) / max(len(got), 1)
        words += sum(len(d.page_content.split()) for d in docs)
        if hit != want:
            misses.append(
                f"{r['case_id']}: missed {', '.join(sorted(want - hit))} (got {', '.join(dict.fromkeys(got))})"
            )
    n = len(rows)
    print(f"chunking={settings.chunking} chunks={len(rag.load_chunks())} cases={n}")
    print(
        f"recall {recall / n:.2f} | all grounding docs found {full / n:.2f} | precision {precision / n:.2f} | words read {words / n:.0f}"
    )
    for m in misses:
        print("  ", m)


if __name__ == "__main__":
    main()
