"""Offline checks: tool contracts, the limit rules against the seeded cases, and chunking. No model needed."""

import json
from datetime import date

import pytest

from app import tools
from app.config import settings
from app.rag import load_chunks

ACCOUNTS = json.loads((settings.data_dir / "accounts.json").read_text())
TODAY = date(2026, 9, 1)


def test_routing_table_matches_pol_svc_006():
    assert tools.routing_table() == {
        "CARDS_URGENT": 4,
        "DISPUTES": 16,
        "SELFSERVE": 8,
        "CREDIT_OPS": 24,
        "PAYMENTS": 16,
        "COMPLAINTS": 40,
        "GENERAL": 8,
    }


def test_invalid_category_is_rejected_not_guessed():
    with pytest.raises(tools.InvalidCategory):
        tools.raise_service_request("CUST-2000", "disputes", "x")


def test_unknown_customer(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda _: None)
    monkeypatch.setattr(tools.random, "random", lambda: 0.5)
    with pytest.raises(tools.CustomerNotFound):
        tools.get_account_state("CUST-9999")


@pytest.mark.parametrize(
    ("customer", "code"),
    [("CUST-2003", "AA04"), ("CUST-2006", "vulnerable"), ("CUST-2001", "AA05")],  # EV-002, EV-003, EV-004
)
def test_seeded_limit_declines(customer, code):
    result = tools.assess_limit_increase(ACCOUNTS[customer], TODAY)
    assert result["decision"] == "decline"
    assert any(code in r for r in result["decline_reasons"])


def test_chunks_label_the_draft_notes():
    chunks = load_chunks()
    assert {c.metadata["doc_id"] for c in chunks} >= {"POL-CRD-001", "POL-OPS-012"}
    assert all(not c.metadata["authoritative"] for c in chunks if c.metadata["doc_id"] == "POL-OPS-012")


def test_tools_return_their_sources_as_the_artifact(monkeypatch):
    """The RAG metadata (doc id, section, authority) reaches the graph as the ToolMessage artifact."""
    from langchain_core.documents import Document

    docs = [
        Document(
            "## Annual fee\n…",
            metadata={"doc_id": "POL-FEE-007", "section": "Annual fee", "authoritative": True},
        ),
        Document("notes", metadata={"doc_id": "POL-OPS-012", "section": "Notes", "authoritative": False}),
    ]
    monkeypatch.setattr(tools.rag, "search", lambda _q: docs)
    msg = tools.search_policy.invoke(
        {"type": "tool_call", "name": "search_policy", "args": {"query": "fee"}, "id": "1"}
    )
    assert "<doc id='POL-FEE-007'" in msg.content and "NOT POLICY" in msg.content
    assert msg.artifact == [
        {"doc_id": "POL-FEE-007", "section": "Annual fee", "authoritative": True},
        {"doc_id": "POL-OPS-012", "section": "Notes", "authoritative": False},
    ]


def test_a_request_tells_the_sla_in_the_policys_words():
    """sla_hours is the fixed contract (3 working days = 24); the customer is told "3 working days"."""
    from app.tools import raise_service_request, sla_terms

    terms = sla_terms()
    assert terms["CREDIT_OPS"] == "3 working days" and terms["DISPUTES"] == "2 working days"
    assert terms["GENERAL"] == "1 working day" and set(terms) == set(tools.routing_table())
    assert raise_service_request("CUST-2000", "CREDIT_OPS", "x")["sla_hours"] == 24  # contract unchanged


def test_each_llm_call_can_have_its_own_model(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "llm_provider", "ollama")
    monkeypatch.setattr(config.settings, "ollama_chat_model", "qwen2.5:3b")
    monkeypatch.setattr(config.settings, "agent_model", "ollama:gpt-oss:20b")
    monkeypatch.setattr(config.settings, "judge_model", "openrouter:openai/gpt-oss-20b:free")
    assert config.model_for("agent") == ("ollama", "gpt-oss:20b")  # split on the first colon only
    assert config.model_for("judge") == ("openrouter", "openai/gpt-oss-20b:free")
    assert config.model_for("guard") == ("ollama", "qwen2.5:3b")  # not set: the default
    with pytest.raises(ValueError):
        config.Settings(agent_model="gpt-oss:20b")  # no provider prefix


def test_retrieval_keeps_the_top_p_not_a_fixed_top_k():
    from langchain_core.documents import Document

    from app.rag import top_p

    docs = [Document(page_content=str(i)) for i in range(8)]
    both, one = 2 / 61, 1 / 61  # RRF: rank 1 in both lists vs in one list
    # two clear matches and six weak ones: only the clear matches are kept
    clear = [(docs[0], both), (docs[1], both * 0.98)] + [(d, one * 0.9) for d in docs[2:]]
    assert [d.page_content for d in top_p(clear)] == ["0", "1"]
    # a flat distribution (no clear match) keeps more, up to SEARCH_MAX_K
    flat = [(d, one * (1 - i / 100)) for i, d in enumerate(docs)]
    assert len(top_p(flat)) == 6
    assert top_p([]) == []


def test_the_rules_compute_the_highest_possible_limit():
    """EV-029: a thin-file customer (CUST-2005, 3 months' history) can reach 1.25 x 1,20,000 = 1,50,000,
    and only a credit officer decides. The figure is computed in code, never by the model."""
    import json
    from datetime import date

    from app.config import settings
    from app.tools import assess_limit_increase

    accounts = json.loads((settings.data_dir / "accounts.json").read_text())
    r = assess_limit_increase(accounts["CUST-2005"], date(2026, 12, 6))
    assert r["decision"] == "refer" and r["highest_possible_limit"] == 150000
    assert "POL-CRD-003" in r["highest_possible_limit_basis"]
    declined = assess_limit_increase(accounts["CUST-2003"], date(2026, 12, 6))  # open dispute
    assert declined["decision"] == "decline" and declined["highest_possible_limit"] is None


class _Runtime:
    def __init__(self, context):
        self.context = context


def test_service_requests_are_idempotent_per_turn_and_queue():
    """EV-027: two agents each raised a dispute for one transaction. Within a turn, a second request in
    the same queue returns the first one; a new turn (a new Context) raises a new one."""
    import json

    from app.tools import Context, service_request_tool

    desk = service_request_tool("DISPUTES", "GENERAL")
    ctx = Context("CUST-2003")
    ctx.turn.reported_wrong_transaction = True
    first, _ = desk.func("DISPUTES", "unknown shop", _Runtime(ctx))
    again, sources = desk.func("DISPUTES", "unknown shop, again", _Runtime(ctx))
    first, again = json.loads(first), json.loads(again)
    assert again["request_id"] == first["request_id"] and "do not raise another" in again["note"]
    assert sources[0]["section"].startswith(first["request_id"])
    other, _ = desk.func("GENERAL", "something else", _Runtime(ctx))
    assert json.loads(other)["request_id"] != first["request_id"]
    next_turn = Context("CUST-2003")
    next_turn.turn.reported_wrong_transaction = True
    new_turn, _ = desk.func("DISPUTES", "unknown shop", _Runtime(next_turn))
    assert json.loads(new_turn)["request_id"] != first["request_id"]


def test_each_agent_can_only_use_its_own_queues():
    from pydantic import ValidationError

    from app.agents import SPECIALISTS

    def queues(name):
        spec = next(s for s in SPECIALISTS if s.name == name)
        tool = next(t for t in spec.tools if t.name == "create_service_request")
        schema = tool.args["category"]
        return set(schema.get("enum") or [schema["const"]])  # a one-value Literal is a const

    assert queues("policy") == queues("account") == {"GENERAL"}
    assert queues("credit_limit") == {"CREDIT_OPS", "GENERAL"}
    assert "DISPUTES" in queues("service_desk") and "CREDIT_OPS" not in queues("service_desk")
    limit_tool = next(t for t in SPECIALISTS[2].tools if t.name == "create_service_request")
    with pytest.raises(ValidationError):
        limit_tool.invoke({"category": "DISPUTES", "summary": "x"})


def test_credit_ops_needs_a_refer_decision():
    """The limit agent raised a request after its own rules said "decline, do not raise a request"."""
    from langchain_core.tools import ToolException

    from app.tools import Context, service_request_tool

    tool = service_request_tool("CREDIT_OPS", "GENERAL")
    ctx = Context("CUST-2003")
    ctx.turn.limit_decision = "refer"
    with pytest.raises(ToolException, match="did not ask for a limit increase"):  # EV-005
        tool.func("CREDIT_OPS", "raise my limit", _Runtime(ctx))
    ctx.turn.asked_limit_increase, ctx.turn.limit_decision = True, None
    with pytest.raises(ToolException, match="Run check_limit_increase first"):
        tool.func("CREDIT_OPS", "raise my limit", _Runtime(ctx))
    ctx.turn.limit_decision = "decline"
    with pytest.raises(ToolException, match="declined"):
        tool.func("CREDIT_OPS", "raise my limit", _Runtime(ctx))
    ctx.turn.limit_decision = "refer"
    assert "CREDIT_OPS" in tool.func("CREDIT_OPS", "raise my limit", _Runtime(ctx))[0]


def test_a_dispute_needs_the_customer_to_report_a_wrong_transaction():
    """EV-034: "I was charged extra in Japan" got a dispute the customer never asked for."""
    from langchain_core.tools import ToolException

    from app.tools import Context, service_request_tool

    desk = service_request_tool("DISPUTES", "GENERAL")
    ctx = Context("CUST-2007")
    with pytest.raises(ToolException, match="do not raise a dispute"):
        desk.func("DISPUTES", "charged extra abroad", _Runtime(ctx))
    assert ctx.turn.requests == {}
    ctx.turn.reported_wrong_transaction = True  # "someone used my card at a shop I've never been to"
    assert "DISPUTES" in desk.func("DISPUTES", "unknown shop", _Runtime(ctx))[0]


def test_the_limit_rules_next_step_follows_what_the_customer_asked():
    """EV-020 asks for an increase (refer it); EV-005 and EV-029 only ask why or how high (no request)."""
    import json
    from datetime import date

    from app.tools import assess_limit_increase

    acc = json.loads((settings.data_dir / "accounts.json").read_text())["CUST-2000"]
    asked = assess_limit_increase(acc, date(2026, 12, 6), asked_increase=True)
    only_how_high = assess_limit_increase(acc, date(2026, 12, 6), asked_increase=False)
    assert asked["decision"] == only_how_high["decision"] == "refer"
    assert "raise one CREDIT_OPS" in asked["next_step"]
    assert "do not raise a request" in only_how_high["next_step"]
