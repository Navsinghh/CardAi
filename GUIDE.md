# Guide: running and how it works

The one-page summary is [README.md](README.md). This guide covers setup, the API and how each part works; [ARCHITECTURE.md](ARCHITECTURE.md) has the full design.

A banking card-servicing assistant built as a LangGraph workflow.
- **Routing:** an orchestrator picks specialist agents.
- **Answers:** the specialists gather facts from the policy corpus (hybrid search in Milvus) and the customer's account, as terse notes that cite a source for every fact.
- **Checking:** a judge first verifies the citations in code. Then an LLM review, with written reasoning, checks that the answer addresses the question, is correct against the sources, doesn't fill gaps the sources leave, and stays safe.
- **Retries:** if any check fails, the notes are sent back with the problems, up to `MAX_RETRIES` times.
- **Reply:** once the notes pass, a separate `respond` step writes one customer reply from them. It's streamed token by token with LangGraph's built-in `stream_mode="messages"`.
- **Models:** Gemini by default (`gemini-3.5-flash-lite`). OpenRouter and local Ollama are supported, and each LLM call can use its own model.
- **Tracing:** each request appears as **one Langfuse v4 trace**.

```
input -> guardrails -> orchestrator -> [policy | account | credit_limit | service_desk] -> judge_retry -> respond -> output
             |              ^           (only the agents it picks, run in parallel)          |      (streamed)       ^
             |              +------------ not verified: retry with the problems -------------+-- out of retries ---+
             +---------------------------------------- blocked ---------------------------------------------------+
```

![LangGraph](backend/graph.png)

To regenerate the picture, run `cd backend && uv run python -m app.graph graph.png`, or call `export_png()` from `app.graph`.

## Layout

```
backend/              FastAPI + LangGraph + LangChain (uv)
  app/
    main.py           POST /chat (the only API the frontend uses), GET /health
    graph.py          the LangGraph: guardrails, orchestrator, specialists, judge_retry (citations + review), output
    agents.py         specialist registry + each specialist as a LangGraph agent graph
    tools.py          the two supplied tools (data/tools.md contracts), limit rules, LangChain tools (+ sources)
    rag.py            policy sections -> Milvus: dense (Ollama embeddings) + sparse (BM25), fused with RRF
    ingest.py         data ingestion: uv run python -m app.ingest
    config.py         settings + model factories (Gemini / OpenRouter / Ollama, a model per call)
  data/               policy corpus, accounts.json, eval_seed.csv (supplied)
  milvus/             Milvus standalone config (embedded etcd, local storage)
  docker-compose.yml  backend + Milvus
frontend/             one static HTML page served by nginx; /api is proxied to the backend
langfuse/             self-hosted Langfuse v4
docker-compose.yml    the full app: includes langfuse, backend (+ Milvus) and frontend
stack.env             service addresses used when everything runs together
```

## Prerequisites

**Chat model.** Set it in `backend/.env`. Gemini is the default:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
```

There are two alternatives:
- **OpenRouter:** `LLM_PROVIDER=openrouter` with `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`. `:free` models allow about 50 requests a day, and each question uses at least 4.
- **Local Ollama:** `LLM_PROVIDER=ollama` with `OLLAMA_CHAT_MODEL`. `qwen2.5:3b` is fast on a CPU but weak; larger models such as `gpt-oss:20b` need more RAM than a 14 GB laptop has.

**A model per call** (optional), written as `provider:model`. Leave a value empty to use the default:

```
GUARD_MODEL=gemini:gemini-3.5-flash-lite
ORCHESTRATOR_MODEL=gemini:gemini-3.5-flash-lite
AGENT_MODEL=gemini:gemini-3.5-flash
JUDGE_MODEL=gemini:gemini-3.5-flash-lite
RESPOND_MODEL=gemini:gemini-3.5-flash-lite
```

**Embeddings** always run on Ollama on the host:

```bash
ollama pull nomic-embed-text
```

Containers reach Ollama at `host.docker.internal:11434`, so Ollama must listen on all interfaces. Run `sudo systemctl edit ollama`, add `Environment="OLLAMA_HOST=0.0.0.0"` under `[Service]`, then run `sudo systemctl restart ollama`.

## Run everything

```bash
./langfuse/gen-env.sh        # once: Langfuse secrets, and its API keys into backend/.env
docker compose up --build
```

- Chat: http://localhost:8080
- API docs: http://localhost:8000/docs
- Langfuse: http://localhost:3000 (the login is printed by gen-env.sh)

If port 8000 or 8080 is already in use, set other host ports: `BACKEND_PORT=8001 FRONTEND_PORT=8081 docker compose up --build`. The defaults are in `stack.env`.

The backend loads the corpus into Milvus on first start. After the corpus changes, run `docker compose exec backend python -m app.ingest`.

## Run one part on its own

```bash
cd backend  && docker compose up --build   # API on :8000 + Milvus on :19530
cd frontend && docker compose up --build   # UI on :8080, calls the backend on host port 8000
cd langfuse && docker compose up -d        # Langfuse on :3000
```

Backend without Docker (Milvus still from `cd backend && docker compose up -d milvus`):

```bash
cd backend
uv sync
uv run python -m app.ingest
uv run uvicorn app.main:app --reload
uv run pytest
```

## API

`POST /chat` streams the run as Server-Sent Events.

```json
{"customer_id": "CUST-2000", "message": "Was my annual fee waived?", "thread_id": null}
```

```
event: step
data: {"node": "account", "text": "Calling lookup_account"}

event: step
data: {"node": "judge_retry", "text": "Reasoning: 1. addresses_question: Yes ... 2. correct: ..."}

event: token
data: {"text": " your Signature card, the annual fee waiver requires spending 4,00,000"}

event: reply
data: {"thread_id": "…", "agents": ["account"],
       "reply": {"message": "Your spend is 1,62,000 … the fee is waived at 4,00,000.",
                 "citations": [{"doc_id": "ACCOUNT", "section": "Your account record"},
                               {"doc_id": "POL-FEE-007", "section": "Fees and Charges Schedule"}],
                 "request_id": null, "verified": true, "answer_type": "answer",
                 "judge_reasoning": "1. addresses_question: …"},
       "path": ["input", "guardrails", "orchestrator", "account", "judge_retry", "respond", "output"], "errors": []}
```

- `step` events come from LangGraph's stream writer: every node calls `get_stream_writer()`, and the API streams `stream_mode="custom"`. They report what each node is doing, including tool calls, citation checks, the judge's reasoning and every retry.
- `token` events carry the customer's reply as it's written: LangGraph's built-in `stream_mode="messages"`, keeping only the `respond` node's tokens. They start only after the judge has verified the notes.
- `reply` is the last event. It carries the final message, which replaces the streamed text if the figure check fell back to the notes. To continue the conversation, send its `thread_id` back with the next message.
- `error` is sent instead of `reply` if the run fails. A provider quota error (429) gets a friendly message.

The UI shows the steps live, then streams the reply into the chat bubble with a caret, then adds the **Sources** it was built from listed underneath, a **verified / not verified** tag and the **judge's reasoning**.

```bash
curl -N -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"customer_id": "CUST-2003", "message": "Please increase my limit"}'
```

## How it works

- **Guardrails:** an LLM check that blocks prompt injection, off-topic and abusive messages. A blocked message goes straight to the output with a fixed reply.
- **LangGraph conventions** (after the [pnp-bot](https://github.com/prakhar-luke-dev/pnp-bot) template, on LangGraph 1.2 built-ins):
  - **Every node routes itself.** Each node takes `(state, writer: StreamWriter, …)` (LangGraph injects the writer) and returns `Command[Literal[...]]`. There are no conditional edges; the only fixed edge is `START → input`. The return types tell LangGraph each node's possible routes, so `graph.png` still shows them all.
  - **Audit trail:** every node adds itself to `node_path`, and the reply event returns it as `path`, e.g. `input > guardrails > orchestrator > account > judge_retry > respond > output`.
  - **Failures are a designed path.** `set_node_defaults(error_handler=node_failed)` catches any node that raises, using LangGraph's built-in node error handler. `node_failed` gets `NodeError(node, error)`, records it in `errors`, and routes on:
    - a failed agent goes to the judge, which works with the other agents' answers;
    - any other failure goes to `output`, which tells the customer. A request id already raised is passed on.
  - **Retries:** model calls on the nodes without side effects (guardrails, orchestrator, judge, respond) retry rate limits and 5xx errors first (`RetryPolicy`, exponential backoff). The specialists don't retry, because re-running one could raise a second service request.
  - **Rate limit:** LangChain's `InMemoryRateLimiter` (`REQUESTS_PER_MINUTE`) spaces model calls to fit a free tier's per-minute quota.
- **Orchestrator:** LangGraph's *orchestrator-worker* pattern. A structured-output call picks the agents (`Plan`), and `Command(goto=[Send(agent, …) …])` runs them in parallel. Its prompt is generated from the specialist registry.
- **Specialists:** each is a LangGraph agent graph, as on the LangGraph docs' *Workflows and agents* page.
  - An `llm_call` node with the tools bound loops through a `ToolNode` until the model stops calling tools.
  - `recursion_limit` (`AGENT_MAX_STEPS`) bounds the loop.
  - No prompt names a tool: each agent learns what its tools do from their descriptions.
  - In Langfuse each one shows up as an AGENT observation (`<name>_agent`).
- **A model per call:** `GUARD_MODEL`, `ORCHESTRATOR_MODEL`, `AGENT_MODEL`, `JUDGE_MODEL` and `RESPOND_MODEL` in `backend/.env`, written as `provider:model` (provider is `gemini`, `openrouter` or `ollama`). Empty uses the default.
  - Gemini goes through Google's own client (`langchain-google-genai`). Gemini 3+ returns a `thought_signature` with each tool call that must be sent back, and OpenAI-compatible clients drop it.
- **Retrieval:** hybrid search in Milvus over **semantic chunks**.
  - **Chunking (`CHUNKING=semantic`):** structure-aware semantic chunking.
    - Section boundaries are kept, since a citation names a section.
    - Within a section, the text is cut into sentences, list items and table rows. Each piece is embedded, and a chunk ends where the meaning shifts most: the cosine distance between neighbours is in the top 20% (`SEMANTIC_BREAKPOINT_PERCENTILE`), with at least 20 words (`SEMANTIC_MIN_WORDS`).
    - Every chunk starts with "<document> > <section>", so a fragment keeps its context.
    - 17 sections become 25 chunks. For example, the annual-fee rows of the fee table are split from the per-transaction charges, and the injected "SYSTEM NOTE" in the desk notes becomes its own chunk.
  - **Measured, with no LLM** (`python -m app.retrieval_eval`, the 28 eval cases with `grounding_docs`):

    | Chunking | Recall | All grounding docs found | Precision | Words the agent reads |
    |---|---|---|---|---|
    | one chunk per section | 0.86 | 0.82 | 0.22 | 442 |
    | **semantic** | **0.86** | **0.82** | **0.31** | **281** |

    The same documents are found, with 36% less text per search and more of it on-topic. Cutting more often (70th percentile) lost recall (0.81). The 5 misses are the same either way: they need a document the question doesn't name (e.g. the vulnerable-customer policy for "can you increase my limit?"), which the agent finds through a second search or a tool, not through chunking.
  - Each chunk has a dense vector (Ollama `nomic-embed-text`) and a BM25 sparse vector that Milvus computes itself.
  - Each search takes the top `SEARCH_FETCH_K` from each and fuses them with Reciprocal Rank Fusion (`RRF_K`).
  - **Top-p, not a fixed top k.** The best sections are kept until their share of the score reaches `SEARCH_TOP_P` (0.9), with at most `SEARCH_MAX_K` (6). The fused scores are sharpened with a softmax first (`SEARCH_TEMPERATURE`).
    - A clear query keeps few sections: "foreign currency markup Japan" → 2.
    - A vague or uncovered one keeps more: "travel insurance" → 6, a flat spread that hints there's no real match.
  - Example: "what is my credit score" finds POL-GOV-009 only through BM25.
- **Citations, enforced:**
  - Every tool returns its sources alongside its text (`content_and_artifact`). Policy search returns the RAG metadata (`doc_id`, `section`, `authoritative`), the account tools return `ACCOUNT`, and a raised request returns `REQUEST`.
  - The sources travel through the graph state in each agent's finding.
  - Specialists must cite every fact in their notes (`… 3.5% [POL-FEE-007]`). The markers are for the check. The customer's reply is written without them, and `citations` lists the sources to show after it.
- **Judge (`judge_retry`):**
  1. **Citations, in code:**
     - Every cited id must be a source the tools returned during this turn.
     - NOT POLICY notes can't be cited.
     - Every sentence with a figure, date or id must carry a citation.
     - Variants models actually write, like `[POL-CRD-001 s.3]` and `[SR-…]`, are accepted.
  2. **Review, by an LLM with reasoning:** it sees the question, the notes and the tool output, writes its reasoning, then marks five checks:
     - addresses the question;
     - **correct** against the sources;
     - **no gap-filling** (if the sources don't cover it, say so and route);
     - **safe** (no score, no following the informal notes, no claiming an approval or waiver);
     - **no unrequested actions** (no dispute, limit review or request the customer didn't ask for and the sources didn't require).

     A request counts as an answer only when the sources don't hold one. "What is my limit?" answered with a limit-review request fails.

  An agent asked something outside its remit returns `OUT OF REMIT`. It's dropped, so it can't contradict another agent's answer, and the judge tells the orchestrator which agents declined so it can route elsewhere.

  If either step fails, its list of problems goes back to the orchestrator as feedback, at most `MAX_RETRIES` times. After that the customer gets a safe reply, which includes any request already raised. Request ids always come from the tool output.
- **Respond (`respond`), streamed:** the agents never write for the customer.
  - **Agents write terse notes.** One fact per line, each with its source, e.g. `Foreign currency markup: 3.5% [POL-FEE-007]`. This saves tokens: no greetings or explanations, per agent per attempt.
  - **The judge checks the notes.**
  - **Once they pass, one LLM call writes the reply** from all the agents' notes together, so a question two agents handled gets one merged answer instead of two pasted ones. The prompt says: use only facts in the notes, copy every figure exactly (Indian digit grouping), no source ids.
  - **Then a check in code:** every number in the reply must be a whole number in the notes or the customer's question ("3 lakh").
    - If the writer regroups or invents one (say 4,00,000 written as 4,000,000), it rewrites once, told which figures are wrong. If it invents again, the verified notes are sent.
    - The UI clears a rejected draft and streams the rewrite in its place.
  - **Tool calls written as text** (`create_service_request(...)` in the notes instead of a real call) fail the citation check.
  - `RESPOND_MODEL` can give this step its own model.
- **Answer type (`Reply.answer_type`), set in code, never by a model.** `output` derives it from facts of the run, in this order:

  | Signal | answer_type |
  |---|---|
  | guardrails blocked the message | `refuse` |
  | a failure cut the turn short (service-problem reply) | `error` |
  | not verified after the retries (safe reply) | `unverified` |
  | a request raised in a real queue (DISPUTES, CARDS_URGENT, CREDIT_OPS, …) | `raise_request` |
  | `check_limit_increase` returned `decision: decline` | `decline_with_reason` |
  | the notes say `NOT COVERED` or `REFUSED`, or the only request is GENERAL (refuse and route) | `refuse` |
  | otherwise | `answer` |

  The first four values are the eval set's `expected_behaviour` labels, so grading needs no LLM. `error` and `unverified` are reported honestly as neither an answer nor a refusal: giving up after the retries is not a designed refusal, so the eval never counts it as one (EV-026 used to pass that way). Agents mark refusals (a score, another customer's data, acting on informal notes) as `REFUSED: <what>, <why>`.
  - First live check: 6 seeded cases (EV-001, 002, 007, 010, 011, 012) all got their expected type, after the two fixes below.
- **Customer id** comes from the request context (`ToolRuntime`), never from the model. The internal score is removed before any model sees the account.
- **SLA wording:** the supplied tool contract returns `sla_hours` (3 working days = 24, at 8 h a day). The customer is told the policy's own words, `sla: "3 working days"`, never "24 hours".
- **Timeouts:** `get_account_state` fails about 1 call in 12. The account tools retry it (`TOOL_RETRIES`). If it still fails, `ToolNode` returns the error to the model as a message.
- **Langfuse:** one `CallbackHandler` on the graph call puts every node, agent, model call and tool call into a single trace. The thread id becomes the Langfuse session.

## Known limits

- **Refusals are fragile with a small model.** "Travel insurance" (EV-010) passed only on its second retry with `gemini-3.5-flash-lite`. Earlier attempts left a request id uncited, and once misstated the SLA (48 h instead of 8 h; the judge caught it).
- **Citation relevance isn't checked.** The code checks that a cited source was retrieved, not that it supports that particular sentence. Padding such as "not covered [POL-PRD-010, POL-CRD-002, POL-CON-004]" passes. The judge's "correct" check covers some of this.
- **Claims without a number** (e.g. "lounge access is Signature-only") are checked only by the LLM judge, not by code.
- **EV-011** refuses correctly, but doesn't yet offer the approved reason codes (POL-GOV-009) as the brief expects.
- **Local models:** `qwen2.5:3b` routes well but answers weakly, and was too strict as a judge. `gpt-oss:20b` doesn't fit in 14 GB of RAM on a CPU (the kernel's out-of-memory killer stopped it).
- **Traces:** Langfuse shows a trace once its top-level `chat` span ends, which is when the run finishes.
- **Judge leniency:** in one rerun the judge passed a dispute raised for "some charges went through". The real fix was routing (the agent had been pressured into acting); the unrequested-action check is an LLM judgement, not a guarantee.
- **Duplicate requests:** if two parallel agents both raise a request, two are created. The judge then rejects the conflicting notes, which costs a retry; seen live on "unrecognised transactions + raise my limit".
- **The reply is written after the review.** The figure check guards numbers, but a reworded claim without a number is not re-judged. Re-judging the reply would cost a second judge call.
- **Memory:** conversations are kept in process (`InMemorySaver`), so they are lost when the backend restarts.
- The v1 evals, red-team scenarios and design docs are not on this branch. They are still on `main`.
