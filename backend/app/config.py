"""Settings from the environment (backend/.env locally, env_file in Docker)."""

from collections.abc import Callable
from datetime import date
from functools import cache
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


PROVIDERS = ("ollama", "openrouter", "gemini")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Default chat model: Gemini or OpenRouter (hosted) or Ollama (local). It must support tool calling.
    llm_provider: Literal["ollama", "openrouter", "gemini"] = "ollama"
    openrouter_api_key: str | None = None
    openrouter_model: str = "anthropic/claude-haiku-5.5"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Requests per minute to the hosted provider, shared by every model call in the process (LangChain's
    # InMemoryRateLimiter), so a free tier's per-minute quota slows the run instead of failing it.
    # Empty = no limit. Gemini's free tier allows 15 per minute per model.
    requests_per_minute: float | None = None
    max_tokens: int = 1024  # per reply; without it OpenRouter reserves the model's maximum
    # Seconds before a hosted model call is abandoned. Without it a dropped connection hangs the turn for
    # good: the eval waited 18 minutes on sockets bound to an IPv6 address the machine had lost after a
    # network blip, and a hang never raises, so neither the fallback nor the error handler could start.
    request_timeout: float = 30
    model_retries: int = 2  # the client's own retries per call; the graph's RetryPolicy retries the node
    ollama_timeout: float = 120  # local CPU models are slow, so a longer limit, but still a limit
    ollama_chat_model: str = "qwen2.5:3b"  # small and fast on CPU; must support tool calling
    num_ctx: int = 8192  # Ollama's default context is too small for retrieved policy text

    # A different model per LLM call, as "provider:model" (e.g. "ollama:qwen2.5:1.5b",
    # "gemini:gemini-3.5-flash", "openrouter:openai/gpt-oss-20b:free"). Empty = the default model above.
    # Small, fast models suit the simple calls (screening, routing); the agents need good tool calling.
    guard_model: str | None = None  # guardrails: classify the message
    orchestrator_model: str | None = None  # pick the specialist agents
    agent_model: str | None = None  # the specialists: tool calling + the customer's answer
    judge_model: str | None = None  # the judge's review: relevant, correct, no gap-filling, safe
    respond_model: str | None = None  # writes the customer's reply from the verified notes (streamed)
    # Used by every call when its model fails (provider down, quota spent, 5xx), as "provider:model".
    # A different provider from the primary, so one outage cannot take out both. Empty = no fallback.
    fallback_model: str | None = None

    @field_validator(
        "guard_model", "orchestrator_model", "agent_model", "judge_model", "respond_model", "fallback_model"
    )
    @classmethod
    def _provider_prefix(cls, v: str | None) -> str | None:
        if v and v.partition(":")[0] not in PROVIDERS:
            raise ValueError(f"{v!r}: expected '<provider>:<model>', provider one of {PROVIDERS}")
        return v

    # Agent behaviour
    max_retries: int = 3  # times judge_retry may send a rejected answer back to the orchestrator
    history_messages: int = 6  # recent conversation messages each step sees
    search_top_p: float = 0.9  # keep the best sections until their probability adds up to this
    search_temperature: float = 0.25  # softmax temperature over the rescaled RRF scores (lower = sharper)
    search_max_k: int = 6  # never more sections than this per search
    chunking: Literal["section", "semantic"] = "semantic"  # how the corpus is cut (rag.load_chunks)
    semantic_breakpoint_percentile: float = 80  # cut where the meaning shift is in the top 20%
    semantic_min_words: int = 20  # no semantic chunk shorter than this
    search_fetch_k: int = 10  # candidates taken from each of dense and BM25 before fusion
    rrf_k: int = 60  # RRF constant: score = sum of 1 / (rrf_k + rank) over the two lists
    tool_retries: int = 2  # retries of a timed-out account lookup
    upstream_failure_rate: float = 1 / 12  # get_account_state's timeouts (tools.md); 1 to demo an outage
    agent_max_steps: int = 12  # recursion_limit of each specialist graph (llm_call + tool_node steps)

    # Embeddings always run locally on Ollama.
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"

    # Milvus
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "policy_sections"

    data_dir: Path = BACKEND_DIR / "data"
    cors_origins: list[str] = ["http://localhost:8080", "http://localhost:5173"]
    as_of: date | None = None  # the date the limit rules treat as "today"; empty = real date

    # Langfuse: the SDK reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL itself.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "policy_corpus"

    @property
    def today(self) -> date:
        return self.as_of or date.today()


settings = Settings()


Role = Literal["guard", "orchestrator", "agent", "judge", "respond", "fallback"]


def model_for(role: Role | None) -> tuple[str, str]:
    """(provider, model) for one kind of LLM call: its own setting if given, else the default."""
    spec = getattr(settings, f"{role}_model") if role else None
    if spec:
        provider, _, model = spec.partition(":")  # first colon only: "ollama:gpt-oss:20b"
        return provider, model
    default = {
        "openrouter": settings.openrouter_model,
        "gemini": settings.gemini_model,
        "ollama": settings.ollama_chat_model,
    }
    return settings.llm_provider, default[settings.llm_provider]


@cache
def rate_limiter() -> InMemoryRateLimiter | None:
    """One limiter for the whole process: the quota is per project, not per model object."""
    if not settings.requests_per_minute:
        return None
    return InMemoryRateLimiter(
        requests_per_second=settings.requests_per_minute / 60, check_every_n_seconds=0.1
    )


def chat_model(role: Role | None = None) -> BaseChatModel:
    provider, model = model_for(role)
    if provider == "gemini":
        # Google's own client: Gemini 3+ returns a thought_signature with each tool call that must be
        # sent back on the next turn, which this client keeps and OpenAI-compatible clients drop.
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=settings.gemini_api_key,
            temperature=0,
            max_tokens=settings.max_tokens,
            rate_limiter=rate_limiter(),
            timeout=settings.request_timeout,
            max_retries=settings.model_retries,
        )
    if provider == "openrouter":
        return ChatOpenAI(
            model=model,
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
            temperature=0,
            max_tokens=settings.max_tokens,
            rate_limiter=rate_limiter(),
            timeout=settings.request_timeout,
            max_retries=settings.model_retries,
        )
    return ChatOllama(
        model=model,
        base_url=settings.ollama_base_url,
        temperature=0,
        num_ctx=settings.num_ctx,
        client_kwargs={"timeout": settings.ollama_timeout},
    )


def with_fallback(role: Role, build: Callable[[BaseChatModel], Runnable] = lambda m: m) -> Runnable:
    """`build` applied to the role's model, falling back to `build` on FALLBACK_MODEL if the call fails.
    `build` is how the caller uses the model (bind_tools, with_structured_output): LangChain's
    with_fallbacks wraps the finished runnable, since a fallback-wrapped model cannot be bound later."""
    primary = build(chat_model(role))
    if not settings.fallback_model or not isinstance(primary, Runnable):
        return primary
    return primary.with_fallbacks([build(chat_model("fallback"))])


def structured_model(schema: type, role: Role | None = None) -> Runnable:
    """The role's chat model forced to return `schema`, with the fallback. Hosted models (OpenRouter,
    Gemini) use tool calling; Ollama is more reliable with its native JSON schema mode."""

    def build(model: BaseChatModel) -> Runnable:
        method = "json_schema" if isinstance(model, ChatOllama) else "function_calling"
        return model.with_structured_output(schema, method=method)

    return with_fallback(role, build)
