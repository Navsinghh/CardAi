# Grounded card-servicing agent

```bash
./langfuse/gen-env.sh && docker compose up --build     # chat on :8080, API on :8000, Langfuse on :3000
cd backend && uv run pytest && uv run python -m app.eval   # unit tests, then the eval set
```
Setup, API and how each part works: [GUIDE.md](GUIDE.md). Full design, the four Break scenarios and Scale: [ARCHITECTURE.md](ARCHITECTURE.md). Eval results: [results.md](backend/eval/results.md); traced output for five requests: [sample_traces.md](backend/eval/sample_traces.md).

## 1. What I built

The agent is a LangGraph workflow that answers card questions from the policy corpus and the customer's own account.
- **Screening and routing:** a guardrails step screens each message, and an orchestrator sends it to one or more of four specialist agents (policy, account, credit limit, service desk), which run in parallel.
- **Facts:** the agents call the supplied tools and a hybrid retriever (Milvus dense + BM25, fused with RRF, semantic chunks, top-p), and return terse notes that cite a source for every fact.
- **Checks:** a judge verifies the citations in code, then an LLM review checks five things: answers the question, correct, no gap-filling, safe, no unrequested actions. A rejected answer is retried with the problems, at most twice.
- **Reply:** a final step streams the customer's reply from the verified notes, and code checks that every figure in it is in the notes.
- **Rules in code:** limit decisions, request routing and SLAs never depend on the model. Requests are scoped to each agent's queues, raised once per queue per turn, and only for actions the customer asked for. The orchestrator decides that once per turn, and the tools enforce it.
- **Designed outcomes:** `answer_type` is set in code (answer, decline_with_reason, raise_request, refuse, error, unverified) and graded against the eval set, together with per-case content checks (figures that must and must not appear). A refusal is a designed outcome (`NOT COVERED` / `REFUSED`, then a GENERAL request), and so is an upstream failure: fixed wording from LangGraph's error handler.
- **Operations:**
  - Langfuse traces with tokens, latency and errors.
  - A prompt version in every trace and reply.
  - A fallback model, and a CI eval gate.

## 2. What I deliberately did not build, and why

- **No answer cache, no shared rate limiter, no Postgres checkpointer.** One process and a handful of users don't need them. Where they go is in ARCHITECTURE §16.
- **No tenancy.** There is one corpus. The design is a tenant id enforced from the request context, the way the customer id is already: never chosen by the model.
- **No reranker.** At 25 chunks, RRF plus top-p finds what the corpus can answer (recall 0.86). A reranker pays off at 100× the corpus.
- **No LLM grading in the eval.** `answer_type` and the key figures are graded in code, so the eval is cheap, deterministic and usable as a CI gate. The cost: it checks the figures listed per case, not every word.
- **No framework agent (`create_agent`).** The specialist loop is the documented LangGraph pattern in about 15 lines, so every step can be explained.

## 3. What I would do next, given another day

1. **Measure variance:** run the 36 cases several times (each run takes about 25 minutes at the free tier's 14 requests a minute) and report each case's pass rate, not one run.
2. **A circuit breaker:** when the primary says "retry in 19 h", skip it straight to the fallback instead of waiting about 38 s per call.
3. **Have the judge re-check the final reworded reply,** not only the notes. Today only its figures are checked in code.
4. **Merge needs within a queue:** requests are now one per queue per turn, so two different GENERAL needs in one message share a request, and the second summary is lost.
5. **Offer the approved reason codes on a score refusal** (EV-011, POL-GOV-009).

## 4. What I would not trust, and how you would find out

| Don't trust | Why | How you'd find out |
|---|---|---|
| The pass rate | **35/36 (97%)**, pieced together from two runs. The last full run lost its network before the 36th case ([its 35 results](backend/eval/run_interrupted.log): 34 pass); EV-036 was then re-run and passed. [results.md](backend/eval/results.md) is the full run before that, 34/36. The reply type, key figures and requests raised are all graded in code. That grading found real defects type-only grading passed: a Classic holder told about "your Signature card" (EV-017), two dispute requests for one transaction (EV-027), an invented "request ID POL-SVC-006" (EV-010), and requests nobody asked for (EV-005, EV-034). All are fixed in code. The one failure, EV-031 (card not received → CARDS_URGENT instead of GENERAL), varies between runs, and its note calls the label debatable. | Rerun `uv run python -m app.eval` a few times and compare `backend/eval/results.csv` |
| The judge | It's a small model's judgement. It once passed a dispute the customer never asked for (fixed by routing, not by the judge). | Langfuse: filter verified replies with a `create_service_request` the customer didn't ask for |
| The reply's wording | It is written *after* the judge. Only its figures are checked in code, so a reworded claim without a number isn't re-checked. | Compare `respond` output with the notes in the trace |
| The fallback model | qwen 3B is much weaker. It answers whenever Gemini fails, and the judge is then also qwen. | Traces show `ChatOllama` generations; the eval refuses the fallback unless `--allow-fallback` |
| Time-dependent rules | "Today" moves: EV-023's expected decline stops being right on 2026-12-19. The eval pins the date. | Run with `AS_OF=2026-12-20` |
| Latency | 25–45 s per question on a free tier, from 5+ sequential calls. Fine for a demo, not for a contact centre. | The Langfuse latency view; `seconds` in the eval results |
| Data handling | The synthetic accounts and corpus are sent to Google's API. Acceptable for synthetic data; for real data it needs a provider agreement or a local model. | `LLM_PROVIDER` in `backend/.env` |
