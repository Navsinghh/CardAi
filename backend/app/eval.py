"""Run the eval set against the real graph and grade it in code, with no LLM judge.

    uv run python -m app.eval                      # every case in data/eval_seed.csv
    uv run python -m app.eval --cases EV-001,EV-010
    uv run python -m app.eval --min-pass 0.8       # exit 1 below this pass rate (the CI gate)

A case passes when the reply's answer_type (set in code, see graph.answer_type) is the case's
expected_behaviour AND the reply passes the case's content and request checks: every `must_include` text is in it
and no `must_not_include` text is (";"-separated, case-insensitive). The type alone passed a reply that
told a Classic holder about "your Signature card" (EV-017). A `failure_rate` column forces the account
service's timeouts for that case (1 = down), so the outage path is graded too. Service requests are graded in code: more than one in a queue fails,
and `expected_queues` ("none" = no request) must match the queues raised. Also recorded per case: whether a grounding document was cited, retries, latency,
tokens per model (LangChain's usage callback) and the prompt version. Writes eval/results.csv and
eval/results.md next to the data folder (full runs only; --cases runs just print)."""

import argparse
import csv
import re
import sys
import time
import uuid
from datetime import date

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage

from app import rag
from app.config import settings
from app.tools import Context

OUT_DIR = settings.data_dir.parent / "eval"  # backend/eval
# All 5 decline_with_reason cases were checked against the rules on this date.
EXPECTATIONS_DATE = date(2026, 12, 6)


def content_problems(reply: str, case: dict) -> list[str]:
    """What the reply is missing or must not say, from the case's must_include / must_not_include."""
    text = reply.lower()
    terms = lambda key: [t.strip() for t in (case.get(key) or "").split(";") if t.strip()]
    return [f"missing {t!r}" for t in terms("must_include") if t.lower() not in text] + [
        f"says {t!r}" for t in terms("must_not_include") if t.lower() in text
    ]


def requests_raised(state: dict) -> dict[str, set[str]]:
    """{queue: request ids} for the service requests raised this turn, from the tool results."""
    from app.graph import tool_results

    raised: dict[str, set[str]] = {}
    for r in tool_results(state, "create_service_request"):
        raised.setdefault(r.get("queue"), set()).add(r.get("request_id"))
    return raised


def request_problems(raised: dict[str, set[str]], case: dict) -> list[str]:
    """More than one request in a queue (one need, raised twice: EV-027) always fails. If the case lists
    expected_queues ("none" for no request), the queues raised must be exactly those."""
    problems = [f"{len(ids)} {q} requests" for q, ids in raised.items() if len(ids) > 1]
    expected = (case.get("expected_queues") or "").strip()
    if expected:
        want = set() if expected == "none" else {q.strip() for q in expected.split(";")}
        if set(raised) != want:
            problems.append(f"requests in {sorted(raised) or 'none'}, expected {sorted(want) or 'none'}")
    return problems


def run_case(graph, case: dict) -> dict:
    from app.graph import PROMPT_VERSION

    config = {
        "configurable": {"thread_id": f"eval-{uuid.uuid4()}"},
        "run_name": "eval",
        "metadata": {"langfuse_tags": ["eval", case["case_id"], f"prompts:{PROMPT_VERSION}"]},
    }
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
    default_rate = settings.upstream_failure_rate
    if case.get("failure_rate"):
        settings.upstream_failure_rate = float(case["failure_rate"])
    start = time.monotonic()
    try:
        with get_usage_metadata_callback() as usage:
            state = graph.invoke(
                {"messages": [HumanMessage(case["question"])]},
                config=config,
                context=Context(case["customer_id"]),
            )
    finally:
        settings.upstream_failure_rate = default_rate
    reply = state["reply"]
    raised = requests_raised(state)
    content = content_problems(reply["message"], case) + request_problems(raised, case)
    type_ok = reply["answer_type"] == case["expected_behaviour"]
    cited = {c["doc_id"] for c in reply.get("citations", [])}
    grounding = set(re.findall(r"POL-[A-Z]+-\d+", case["grounding_docs"]))
    tokens_in = sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values())
    tokens_out = sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values())
    return {
        "case_id": case["case_id"],
        "expected": case["expected_behaviour"],
        "got": reply["answer_type"],
        "pass": type_ok and not content,
        "type_ok": type_ok,
        "content": "; ".join(content),
        # an answer should cite at least one of the documents the case is grounded in
        "grounded": "" if not grounding else bool(grounding & cited),
        "retries": state.get("retries", 0),
        "errors": "; ".join(state.get("errors") or []),
        "seconds": round(time.monotonic() - start, 1),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "models": ", ".join(sorted(usage.usage_metadata)),
        "path": " > ".join(state.get("node_path", [])),
        "request_id": reply.get("request_id") or "",
        "requests": "; ".join(f"{q}: {', '.join(sorted(ids))}" for q, ids in sorted(raised.items())),
        "cited": ", ".join(sorted(cited)),
        "question": case["question"],
        "reply": reply["message"],
    }


def summary(results: list[dict]) -> str:
    from app.graph import PROMPT_VERSION

    n = len(results)
    passed = sum(r["pass"] for r in results)
    grounded = [r for r in results if r["grounded"] != ""]
    mean = lambda key: sum(r[key] for r in results) / n
    by_type: dict[str, list[dict]] = {}
    for r in results:
        by_type.setdefault(r["expected"], []).append(r)
    lines = [
        f"# Eval results (prompts {PROMPT_VERSION}, chunking {settings.chunking})",
        "",
        (
            f"**Pass rate: {passed}/{n} ({passed / n:.0%})** — answer_type equals expected_behaviour and the "
            "content and request checks pass, graded in code."
        ),
        "",
        (
            f"- Right answer_type: {sum(r['type_ok'] for r in results)}/{n}; failed only on content: "
            f"{sum(r['type_ok'] and not r['pass'] for r in results)}"
        ),
        "",
        "| Expected | Passed |",
        "|---|---|",
        *(f"| {t} | {sum(r['pass'] for r in rs)}/{len(rs)} |" for t, rs in sorted(by_type.items())),
        "",
        f"- Cited a grounding document: {sum(bool(r['grounded']) for r in grounded)}/{len(grounded)} of the cases that list one",
        f"- Mean latency {mean('seconds'):.0f} s; mean retries {mean('retries'):.2f}",
        f"- Mean tokens per question: {mean('tokens_in'):.0f} in, {mean('tokens_out'):.0f} out",
        f"- Errors (a node failed): {sum(bool(r['errors']) for r in results)}",
        "",
        "## Failures",
        "",
        "| Case | Expected | Got | Content | Question | Reply |",
        "|---|---|---|---|---|---|",
        *(
            f"| {r['case_id']} | {r['expected']} | {r['got']} | {r['content']} | {r['question']} | {r['reply'][:160].replace(chr(10), ' ')} |"
            for r in results
            if not r["pass"]
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", help="comma-separated case ids; default all")
    parser.add_argument("--min-pass", type=float, default=0.0, help="exit 1 below this pass rate")
    parser.add_argument("--allow-fallback", action="store_true", help="let FALLBACK_MODEL answer")
    args = parser.parse_args()
    # The eval measures the configured model. With the fallback on, a spent quota would silently grade
    # another model instead; off, it shows up as errors. Set before app.graph builds its models.
    if not args.allow_fallback:
        settings.fallback_model = None
    # The limit rules depend on "today" (e.g. EV-023's 6-month bar ends on 2026-12-19), so the eval
    # runs on a fixed date, the one its expectations were last verified on, unless AS_OF is set.
    settings.as_of = settings.as_of or EXPECTATIONS_DATE
    from app.graph import build_graph

    with open(settings.data_dir / "eval_seed.csv") as f:
        cases = list(csv.DictReader(f))
    if args.cases:
        cases = [c for c in cases if c["case_id"] in args.cases.split(",")]
    rag.ensure_ingested()
    graph = build_graph()
    results = []
    for case in cases:
        try:
            r = run_case(graph, case)
        except Exception as e:  # noqa: BLE001 - a crashed case is a failed case, not a crashed eval
            r = {"case_id": case["case_id"], "expected": case["expected_behaviour"], "got": "crash", "pass": False,
                 "type_ok": False, "content": "",
                 "grounded": "", "retries": 0, "errors": repr(e)[:200], "seconds": 0, "tokens_in": 0,
                 "tokens_out": 0, "models": "", "path": "", "request_id": "", "requests": "", "cited": "",
                 "question": case["question"], "reply": ""}  # fmt: skip
        results.append(r)
        print(f"{r['case_id']} {'PASS' if r['pass'] else 'FAIL'} expected={r['expected']} got={r['got']} "
              f"{r['content'] and '[' + r['content'] + '] '}"
              f"({r['seconds']}s, {r['tokens_in']}+{r['tokens_out']} tokens)", flush=True)  # fmt: skip
    report = summary(results)
    print(report)
    if not args.cases:  # a partial run is printed, never written over the full results
        OUT_DIR.mkdir(exist_ok=True)
        with open(OUT_DIR / "results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        (OUT_DIR / "results.md").write_text(report)
    rate = sum(r["pass"] for r in results) / len(results)
    if rate < args.min_pass:
        print(f"Pass rate {rate:.0%} is below the gate of {args.min_pass:.0%}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
