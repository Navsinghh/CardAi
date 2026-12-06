"""HTTP API for the frontend: one chat endpoint (and a health check)."""

import json
import logging
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel

from app.config import settings
from app.graph import PROMPT_VERSION, Reply, build_graph
from app.rag import ensure_ingested
from app.tools import Context

log = logging.getLogger(__name__)

app = FastAPI(title="Card-servicing agent")
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
)

ensure_ingested()  # first start only; re-ingest with `python -m app.ingest`
graph = build_graph()
tracing = bool(settings.langfuse_public_key and settings.langfuse_secret_key)


class ChatRequest(BaseModel):
    customer_id: str
    message: str
    thread_id: str | None = None  # send back the one from the last reply to continue a conversation


class ChatResponse(BaseModel):
    thread_id: str
    reply: Reply
    agents: list[str]  # the specialists the orchestrator chose (empty when the guardrails blocked)
    path: list[str] = []  # the nodes that ran this turn, in order (failed ones marked "(failed)")
    errors: list[str] = []  # nodes that failed this turn and were routed around
    prompt_version: str = PROMPT_VERSION  # hash of the prompts that produced this reply


def run_config(thread_id: str, customer_id: str) -> dict:
    """The graph's run config, built in one place: the conversation's thread, and one Langfuse callback
    handler that puts every step (guardrails, orchestrator, agents, tools, judge, respond) into a
    single trace, with the thread as the Langfuse session."""
    return {
        "run_name": "chat",
        "configurable": {"thread_id": thread_id},
        "callbacks": [CallbackHandler()] if tracing else [],
        "metadata": {
            "langfuse_session_id": thread_id,
            "langfuse_user_id": customer_id,
            "langfuse_tags": [f"prompts:{PROMPT_VERSION}"],  # filter traces by prompt version
            "prompt_version": PROMPT_VERSION,
        },
    }


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """Stream the run as Server-Sent Events.

    event: step   {"node": "...", "text": "..."}   progress from each graph node, as it happens
    event: token  {"text": "..."}                    the customer's reply, as the respond node writes it
    event: reply  ChatResponse                       the final reply (last event)
    event: error  {"detail": "..."}                  if the run fails
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    config = run_config(thread_id, req.customer_id)

    def events():
        state = {}
        try:
            # custom: progress steps (get_stream_writer); messages: LLM tokens as they are generated;
            # values: the state after each step (the last one holds the reply).
            for mode, chunk in graph.stream(
                {"messages": [HumanMessage(req.message)]},
                config=config,
                context=Context(req.customer_id),
                stream_mode=["custom", "messages", "values"],
            ):
                if mode == "custom":
                    yield sse("step", chunk)
                elif mode == "messages":
                    token, meta = chunk
                    # only the customer's reply is streamed: the respond node's tokens
                    if meta.get("langgraph_node") == "respond" and token.text:
                        yield sse("token", {"text": token.text})
                else:
                    state = chunk
            response = ChatResponse(
                thread_id=thread_id,
                reply=state["reply"],
                agents=state["plan"],
                path=state.get("node_path", []),
                errors=state.get("errors", []),
            )
            yield sse("reply", response.model_dump())
        except Exception as e:
            log.exception("chat failed")
            if getattr(e, "status_code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e):
                # the model provider's rate or daily limit (OpenRouter: 429; Gemini: RESOURCE_EXHAUSTED)
                detail = (
                    "The model's usage limit is reached. Try again later, or switch model in backend/.env."
                )
            else:
                detail = str(e)
            yield sse("error", {"detail": detail})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
