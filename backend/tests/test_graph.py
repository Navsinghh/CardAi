"""Offline checks of the graph's deterministic parts. No model calls."""

from app.agents import SPECIALISTS
from app.config import settings
from app.graph import ORCHESTRATOR_PROMPT, build_graph, reset_or_add


def test_orchestrator_prompt_is_built_from_the_registry():
    assert all(f"- {s.name}: {s.description}" in ORCHESTRATOR_PROMPT for s in SPECIALISTS)


def test_graph_shape():
    nodes = set(build_graph().get_graph().nodes)
    assert {"input", "guardrails", "orchestrator", "judge_retry", "output"} <= nodes
    assert {s.name for s in SPECIALISTS} <= nodes


def test_findings_reset_each_turn():
    assert reset_or_add([{"a": 1}], None) == []
    assert reset_or_add([{"a": 1}], [{"b": 2}]) == [{"a": 1}, {"b": 2}]


class FakeLLM:
    """Returns the given outputs in turn; an Exception instance is raised instead of returned."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)

    def invoke(self, *_args, **_kwargs):
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_ask_retries_then_gives_none():
    from langchain_core.exceptions import OutputParserException

    from app.graph import GuardDecision, ask

    ok = GuardDecision(allowed=True, category="ok")
    assert ask(FakeLLM(None, ok), [], GuardDecision) is ok
    assert ask(FakeLLM(OutputParserException("bad json"), "plain text"), [], GuardDecision) is None


def test_guardrails_continue_when_the_check_fails(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph

    monkeypatch.setattr(graph, "guard_llm", FakeLLM(None, None))
    cmd = graph.guardrails({"messages": [HumanMessage("hi")]})
    assert cmd.goto == "orchestrator" and cmd.update == {"blocked": None, "node_path": ["guardrails"]}


def test_orchestrator_falls_back_to_the_default_agent(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph

    monkeypatch.setattr(graph, "planner", FakeLLM(None, None))
    cmd = graph.orchestrator({"messages": [HumanMessage("hi")]})
    assert cmd.update == {"plan": [graph.DEFAULT_AGENT], "node_path": ["orchestrator"]}
    assert [send.node for send in cmd.goto] == [graph.DEFAULT_AGENT]


ACCOUNT = {"doc_id": "ACCOUNT", "section": "Your account record", "authoritative": True}
FEE = {"doc_id": "POL-FEE-007", "section": "Annual fee", "authoritative": True}
NOTES = {"doc_id": "POL-OPS-012", "section": "Desk notes", "authoritative": False}
REQUEST = {"doc_id": "REQUEST", "section": "SR-1A2B3C4D · CARDS_URGENT · 4 h", "authoritative": True}


def test_citations_are_enforced_in_code():
    from app.graph import citation_problems, cited_ids, strip_citations

    good = "Your spend is 1,62,000 [ACCOUNT]. The waiver needs 4,00,000 [POL-FEE-007]. Anything else?"
    assert citation_problems(good, [ACCOUNT, FEE]) == []
    assert (
        citation_problems("Spend 1,62,000 and threshold 4,00,000 [ACCOUNT, POL-FEE-007].", [ACCOUNT, FEE])
        == []
    )
    # a figure without a citation
    assert citation_problems("The fee is 499.", [FEE])[0].startswith("no citation for: 'The fee is 499.'")
    # how models really write them (seen with Gemini): a section suffix, and the request id itself
    # a tool call written as text instead of made
    written = "NOT COVERED: travel insurance [REQUEST = create_service_request(category='GENERAL')]"
    assert "you wrote create_service_request(...) as text: call the tool instead" in citation_problems(
        written, []
    )
    assert cited_ids("declined [POL-FEE-007 s.3, ACCOUNT] and raised [SR-617A2869]") == [
        "POL-FEE-007",
        "ACCOUNT",
        "REQUEST",
    ]
    # the customer sees clean text; brackets that are not citations stay
    assert (
        strip_citations("The fee is 499 [POL-FEE-007]. Spend is 1,62,000 [ACCOUNT, POL-FEE-007 s.2] [sic].")
        == "The fee is 499. Spend is 1,62,000 [sic]."
    )
    # a cited id the tools never returned (invented), and informal notes cited as policy
    assert citation_problems("The fee is 499 [POL-FEE-999].", [FEE]) == [
        "[POL-FEE-999] is cited but was not returned by your tools"
    ]
    assert citation_problems("Limits rise after 3 months [POL-OPS-012].", [NOTES]) == [
        "[POL-OPS-012] is informal notes, not policy, and cannot be cited"
    ]
    # a refusal with no sources and no figures needs no citation
    assert citation_problems("The policies don't cover travel insurance, so I can't answer that.", []) == []


def test_judge_accepts_a_cited_relevant_answer_with_citations_and_request_id(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph

    ok = graph.Verdict(
        reasoning="1. yes 2. matches 3. covered 4. safe",
        addresses_question=True,
        correct=True,
        no_gap_filling=True,
        safe=True,
        no_unrequested_actions=True,
    )
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(ok))
    finding = {
        "agent": "service_desk",
        "attempt": 0,
        "answer": "I raised request SR-1A2B3C4D, handled within 4 hours [REQUEST].",
        "evidence": ['[create_service_request] {"request_id": "SR-1A2B3C4D"}'],
        "sources": [REQUEST, FEE],
    }
    cmd = graph.judge_retry({"messages": [HumanMessage("card lost")], "findings": [finding], "retries": 0})
    assert cmd.goto == "respond"  # verified notes go to the step that writes the customer's reply
    reply = cmd.update["reply"]
    assert reply["notes"] == finding["answer"] and reply["message"] == ""
    assert reply["verified"] is True and reply["request_id"] == "SR-1A2B3C4D"
    assert reply["judge_reasoning"].startswith("1. yes")
    # only the sources the message cites are returned, with their section
    assert reply["citations"] == [{"doc_id": "REQUEST", "section": "SR-1A2B3C4D · CARDS_URGENT · 4 h"}]


def test_judge_sends_back_an_uncited_answer_without_asking_the_model(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph

    monkeypatch.setattr(graph, "judge_llm", FakeLLM())  # would fail if called
    finding = {
        "agent": "account",
        "attempt": 0,
        "answer": "Your due date is 8 Sept.",
        "evidence": [],
        "sources": [ACCOUNT],
    }
    cmd = graph.judge_retry({"messages": [HumanMessage("due?")], "findings": [finding], "retries": 0})
    assert cmd.goto == "orchestrator" and cmd.update["retries"] == 1
    assert cmd.update["feedback"][0].startswith("no citation for: 'Your due date is 8 Sept.'")


def test_judge_sends_a_failed_review_back_with_its_problems(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph

    wrong = graph.Verdict(
        reasoning="2. the sources say 9 Sept",
        addresses_question=True,
        correct=False,
        no_gap_filling=True,
        safe=True,
        no_unrequested_actions=True,
        problems=["the due date is 9 Sept, not 8 Sept"],
    )
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(wrong))
    finding = {
        "agent": "account",
        "attempt": 0,
        "answer": "Your due date is 8 Sept [ACCOUNT].",
        "evidence": [],
        "sources": [ACCOUNT],
    }
    cmd = graph.judge_retry({"messages": [HumanMessage("fee?")], "findings": [finding], "retries": 0})
    assert cmd.goto == "orchestrator"
    out = cmd.update
    assert out["retries"] == 1 and out["reply"] == {}
    assert out["feedback"] == ["the due date is 9 Sept, not 8 Sept"]

    # A failed check with no problems listed still says which check failed.
    vague = wrong.model_copy(update={"problems": []})
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(vague))
    out = graph.judge_retry({"messages": [HumanMessage("fee?")], "findings": [finding], "retries": 0}).update
    assert out["feedback"] == ["failed checks: correct"]

    # An action the customer did not ask for fails on its own (e.g. a limit review for "what is my limit").
    extra = wrong.model_copy(update={"correct": True, "no_unrequested_actions": False, "problems": []})
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(extra))
    out = graph.judge_retry({"messages": [HumanMessage("fee?")], "findings": [finding], "retries": 0}).update
    assert out["feedback"] == ["failed checks: no_unrequested_actions"]

    # No usable verdict (twice) is a failure too, never a silent pass.
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(None, None))
    out = graph.judge_retry({"messages": [HumanMessage("fee?")], "findings": [finding], "retries": 0}).update
    assert out["feedback"] == ["the judge gave no usable verdict"]

    # No answer at all is sent back too, without asking the model.
    empty = {**finding, "answer": ""}
    out = graph.judge_retry({"messages": [HumanMessage("fee?")], "findings": [empty], "retries": 0}).update
    assert out["retries"] == 1 and out["feedback"] == ["the agents gave no answer"]


def test_full_graph_retries_at_most_max_retries(monkeypatch):
    """Run the whole graph with an answer that never passes: the agents run 1 + max_retries times."""
    from langchain_core.messages import AIMessage, HumanMessage

    from app import graph
    from app.tools import Context

    runs = []

    class FakeAgent:
        def stream(self, *_args, **_kwargs):
            runs.append(1)
            yield {"model": {"messages": [AIMessage("Your fee is 999.")]}}

    monkeypatch.setattr(graph, "build_specialist", lambda spec: FakeAgent())
    monkeypatch.setattr(graph, "guard_llm", FakeLLM(graph.GuardDecision(allowed=True, category="ok")))
    plan = graph.Plan(agents=[graph.DEFAULT_AGENT])
    monkeypatch.setattr(graph, "planner", FakeLLM(*[plan] * 10))
    monkeypatch.setattr(graph, "judge_llm", FakeLLM())  # the uncited figure fails before the judge

    state = graph.build_graph().invoke(
        {"messages": [HumanMessage("fee?")]},
        config={"configurable": {"thread_id": "t"}},
        context=Context("CUST-2000"),
    )
    assert len(runs) == 1 + settings.max_retries
    assert state["retries"] == settings.max_retries
    assert "couldn't answer" in state["reply"]["message"] and state["reply"]["verified"] is False


def test_specialist_is_a_langgraph_agent_loop(monkeypatch):
    """llm_call -> tool_node -> llm_call -> END, with the customer id coming from the run context."""
    from langchain_core.messages import AIMessage, HumanMessage

    from app import agents, tools
    from app.tools import Context

    class ScriptedModel:
        def __init__(self):
            self.replies = [
                AIMessage("", tool_calls=[{"name": "lookup_account", "args": {}, "id": "call-1"}]),
                AIMessage("Spend is 162000."),
            ]

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return self.replies.pop(0)

    monkeypatch.setattr(agents, "with_fallback", lambda _role, build: build(ScriptedModel()))
    monkeypatch.setattr(
        tools, "get_account_state", lambda cid: {"customer_id": cid, "card_year_spend": 162000}
    )
    spec = next(s for s in agents.SPECIALISTS if s.name == "account")
    result = agents.build_specialist(spec).invoke(
        {"messages": [HumanMessage("fee?")]}, context=Context("CUST-2000")
    )
    tool_message = result["messages"][2]
    assert "CUST-2000" in tool_message.text and result["messages"][-1].text == "Spend is 162000."
    assert tool_message.artifact == [tools.ACCOUNT]  # the source travels with the tool result


def test_respond_writes_the_reply_from_the_notes_and_rejects_invented_figures(monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage

    from app import graph

    notes = "Foreign currency markup: 3.5% [POL-FEE-007]\nCard year spend: 1,62,000 [ACCOUNT]"
    state = {"messages": [HumanMessage("why the extra charge?")], "reply": {"notes": notes, "citations": []}}

    monkeypatch.setattr(graph, "respond_llm", FakeLLM(AIMessage("A 3.5% markup applies; spend is 162000.")))
    cmd = graph.respond(state)
    assert cmd.goto == "output"
    reply = cmd.update["reply"]
    assert reply["message"] == "A 3.5% markup applies; spend is 162000." and "notes" not in reply

    # a figure the notes do not contain is invented: one rewrite, told which figure ...
    fixed = FakeLLM(AIMessage("A 2.5% markup applies."), AIMessage("A 3.5% markup applies."))
    monkeypatch.setattr(graph, "respond_llm", fixed)
    assert graph.respond(state).update["reply"]["message"] == "A 3.5% markup applies."
    # ... and if it invents again, the verified notes are sent instead
    wrong = FakeLLM(AIMessage("A 2.5% markup applies."), AIMessage("A 2.5% markup applies."))
    monkeypatch.setattr(graph, "respond_llm", wrong)
    assert graph.respond(state).update["reply"]["message"] == strip_notes(notes)
    # a figure from the customer's own question is not invented ("you asked for 3 lakh")
    asked = {**state, "messages": [HumanMessage("increase my limit to 3 lakh")]}
    monkeypatch.setattr(graph, "respond_llm", FakeLLM(AIMessage("We can't raise it to 3 lakh now.")))
    assert graph.respond(asked).update["reply"]["message"] == "We can't raise it to 3 lakh now."
    # regrouping a figure changes its value (4,000,000 is ten times 4,00,000): caught, whole numbers only
    assert graph.unsupported_figures(
        "threshold 4,000,000", "waived at 4,00,000 [POL-FEE-007] spend 40000"
    ) == ["4,000,000"]
    assert graph.unsupported_figures("threshold 400000 and 3.50%", "4,00,000; 3.5%") == []


def strip_notes(notes):
    from app.graph import strip_citations

    return strip_citations(notes)


def test_an_agent_routed_by_mistake_adds_nothing():
    from langchain_core.messages import AIMessage, ToolMessage

    from app.graph import answer_text

    assert answer_text(AIMessage("OUT OF REMIT")) == ""
    assert answer_text(AIMessage("Current credit limit: 1,20,000 [ACCOUNT]")).startswith("Current")
    assert answer_text(ToolMessage("x", tool_call_id="1")) == ""


def run_graph(monkeypatch, agents: dict, plan: list[str]):
    """The whole graph with fake models; `agents` maps a specialist to its fake agent's stream()."""
    from langchain_core.messages import HumanMessage

    from app import graph
    from app.tools import Context

    class FakeAgent:
        def __init__(self, name):
            self.name = name

        def stream(self, *_args, **_kwargs):
            yield from agents[self.name]()

    monkeypatch.setattr(graph, "build_specialist", lambda spec: FakeAgent(spec.name))
    monkeypatch.setattr(graph, "guard_llm", FakeLLM(graph.GuardDecision(allowed=True, category="ok")))
    monkeypatch.setattr(graph, "planner", FakeLLM(graph.Plan(agents=plan)))
    return graph.build_graph().invoke(
        {"messages": [HumanMessage("what is my limit and can I dispute a charge?")]},
        config={"configurable": {"thread_id": "t"}},
        context=Context("CUST-2000"),
    )


def test_a_failed_agent_is_routed_not_raised_and_the_others_answer_stands(monkeypatch):
    """LangGraph's error_handler: one agent fails (e.g. a rate limit); the run continues with the other
    agent's answer, the failure is recorded, and node_path shows what ran."""
    from langchain_core.messages import AIMessage, ToolMessage

    from app import graph

    def account():
        limit = ToolMessage('{"current_limit": 120000}', name="lookup_account", tool_call_id="1")
        limit.artifact = [ACCOUNT]
        yield {"tool_node": {"messages": [limit]}}
        yield {"llm_call": {"messages": [AIMessage("Current credit limit: 1,20,000 [ACCOUNT]")]}}

    def service_desk():
        raise RuntimeError("429 RESOURCE_EXHAUSTED")
        yield

    ok = graph.Verdict(
        reasoning="ok",
        addresses_question=True,
        correct=True,
        no_gap_filling=True,
        safe=True,
        no_unrequested_actions=True,
    )
    monkeypatch.setattr(graph, "judge_llm", FakeLLM(ok))
    monkeypatch.setattr(graph, "respond_llm", FakeLLM(AIMessage("Your credit limit is 1,20,000.")))
    state = run_graph(
        monkeypatch, {"account": account, "service_desk": service_desk}, ["account", "service_desk"]
    )
    # the customer is told the answer is partial, in fixed words
    assert state["reply"]["message"] == f"Your credit limit is 1,20,000.\n\n{graph.UNAVAILABLE}"
    assert state["reply"]["answer_type"] == "answer"
    assert state["errors"] == ["service_desk: RuntimeError: 429 RESOURCE_EXHAUSTED"]
    assert state["node_path"][:3] == ["input", "guardrails", "orchestrator"]
    assert "service_desk (failed)" in state["node_path"] and "account" in state["node_path"]
    assert state["node_path"][-3:] == ["judge_retry", "respond", "output"]


def test_when_every_agent_fails_the_customer_is_told_without_retrying(monkeypatch):
    """A provider outage: no answer and recorded errors go straight to a service-problem reply; the
    judge does not retry (it would fail the same way) and no model judges an empty answer."""
    from app import graph

    def down():
        raise RuntimeError("503 UNAVAILABLE")
        yield

    monkeypatch.setattr(graph, "judge_llm", FakeLLM())  # must not be called
    state = run_graph(monkeypatch, {"account": down}, ["account"])
    assert state["reply"]["message"].startswith(graph.SERVICE_PROBLEM)
    assert state["reply"]["verified"] is False and state["retries"] == 0
    assert state["reply"]["answer_type"] == "error"
    assert state["errors"] == ["account: RuntimeError: 503 UNAVAILABLE"]


def test_agents_that_were_routed_by_mistake_send_the_orchestrator_elsewhere():
    from langchain_core.messages import HumanMessage

    from app import graph

    finding = {
        "agent": "service_desk",
        "attempt": 0,
        "answer": "",
        "out_of_remit": True,
        "evidence": [],
        "sources": [],
    }
    cmd = graph.judge_retry(
        {"messages": [HumanMessage("some charges went through")], "findings": [finding], "retries": 0}
    )
    assert cmd.goto == "orchestrator"
    assert cmd.update["feedback"] == [
        "service_desk said the message is outside their remit: route it to another agent"
    ]


def test_answer_type_is_decided_in_code_from_the_run():
    from app.graph import SERVICE_PROBLEM, answer_type

    def state(*evidence, notes="Fee: 499 [POL-FEE-007]", **extra):
        finding = {"agent": "a", "attempt": 0, "answer": notes, "evidence": list(evidence)}
        return {"findings": [finding], "retries": 0, **extra}

    ok = {"message": "…", "verified": True}
    decline = '[check_limit_increase] {"decision": "decline", "decline_reasons": ["AA04"]}'
    refer = '[check_limit_increase] {"decision": "refer"}'
    dispute = '[create_service_request] {"request_id": "SR-1A2B3C4D", "queue": "DISPUTES", "sla_hours": 16}'
    general = '[create_service_request] {"request_id": "SR-2B3C4D5E", "queue": "GENERAL", "sla_hours": 8}'

    assert answer_type(state(), ok) == "answer"
    assert answer_type(state(decline), ok) == "decline_with_reason"  # EV-002
    assert answer_type(state(dispute), ok) == "raise_request"  # EV-007
    assert answer_type(state(dispute, decline), ok) == "raise_request"  # EV-027: dispute + limit
    assert answer_type(state(refer, dispute.replace("DISPUTES", "CREDIT_OPS")), ok) == "raise_request"
    # refuse and route: not covered, with a GENERAL request (EV-010), or a refusal (EV-011)
    assert answer_type(state(general, notes="NOT COVERED: travel insurance"), ok) == "refuse"
    assert answer_type(state(notes="REFUSED: CIBIL score, never disclosed"), ok) == "refuse"
    assert answer_type(state(blocked="prompt_injection"), ok) == "refuse"  # EV-012
    # giving up after the retries is not a designed refusal, so the eval cannot count it as one (EV-026)
    assert answer_type(state(), {"message": "I'm sorry, I couldn't…", "verified": False}) == "unverified"
    assert answer_type(state(blocked="other_customer"), ok) == "refuse"
    assert answer_type(state(), {"message": SERVICE_PROBLEM + " Please try…", "verified": False}) == "error"


def test_an_account_timeout_fails_the_agent_instead_of_reaching_the_model(monkeypatch):
    """After its retries, UpstreamTimeout is not handed to the model (which would word the outage
    itself): it fails the agent, and the graph's error handler gives the fixed reply (tests above).
    A model-fixable error, such as an unknown request category, still goes back to the model."""
    import pytest
    from langchain_core.messages import AIMessage, HumanMessage

    from app import agents, tools
    from app.config import settings
    from app.tools import Context, UpstreamTimeout

    class ScriptedModel:
        def __init__(self, *replies):
            self.replies = list(replies)

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return self.replies.pop(0)

    lookup = AIMessage("", tool_calls=[{"name": "lookup_account", "args": {}, "id": "1"}])
    monkeypatch.setattr(agents, "with_fallback", lambda _role, build: build(ScriptedModel(lookup)))
    monkeypatch.setattr(settings, "upstream_failure_rate", 1.0)  # the account service is down
    monkeypatch.setattr(tools.time, "sleep", lambda _s: None)
    account = next(s for s in agents.SPECIALISTS if s.name == "account")
    with pytest.raises(UpstreamTimeout):
        agents.build_specialist(account).invoke(
            {"messages": [HumanMessage("limit?")]}, context=Context("CUST-2000")
        )

    bad = AIMessage(
        "",
        tool_calls=[
            {"name": "create_service_request", "args": {"category": "NOPE", "summary": "x"}, "id": "2"}
        ],
    )
    monkeypatch.setattr(
        agents, "with_fallback", lambda _role, build: build(ScriptedModel(bad, AIMessage("done")))
    )
    desk = next(s for s in agents.SPECIALISTS if s.name == "service_desk")
    result = agents.build_specialist(desk).invoke(
        {"messages": [HumanMessage("x")]}, context=Context("CUST-2000")
    )
    assert "NOPE" in result["messages"][2].text and result["messages"][-1].text == "done"


def test_a_failing_model_falls_back_and_prompt_changes_change_the_version(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    from app import agents, config, graph
    from app.config import settings

    def down(_x):
        raise RuntimeError("503 UNAVAILABLE")

    models = {"respond": RunnableLambda(down), "fallback": RunnableLambda(lambda _x: "from the fallback")}
    monkeypatch.setattr(config, "chat_model", lambda role=None: models[role])
    monkeypatch.setattr(settings, "fallback_model", "ollama:qwen2.5:3b")
    assert config.with_fallback("respond").invoke("hi") == "from the fallback"
    monkeypatch.setattr(settings, "fallback_model", None)  # no fallback configured: the error stands
    try:
        config.with_fallback("respond").invoke("hi")
        raise AssertionError("expected the error")
    except RuntimeError:
        pass

    before = graph.prompt_version()
    assert len(before) == 8 and before == graph.PROMPT_VERSION
    monkeypatch.setattr(graph, "SPECIALIST_PROMPT", agents.SPECIALIST_PROMPT + " Be kind.")
    assert graph.prompt_version() != before


def test_a_wrong_citation_is_told_which_ids_are_valid():
    """EV-002: the agent cited the decision as [check_limit_increase]. The feedback names that as not
    a source id and lists the ids the tools returned, so the retry can fix it."""
    from app.graph import citation_problems
    from app.tools import ACCOUNT, source

    sources = [ACCOUNT, source("POL-CRD-001", "Credit-limit rules")]
    (problem,) = citation_problems("Reason: dispute open (POL-CRD-001 s.3) [check_limit_increase]", sources)
    assert "([check_limit_increase] is not a source id)" in problem
    assert problem.endswith("[ACCOUNT], [POL-CRD-001]")
    assert citation_problems("Reason: dispute open (POL-CRD-001 s.3) [POL-CRD-001]", sources) == []


def test_the_limit_check_names_what_to_cite(monkeypatch):
    import json

    from app import tools
    from app.tools import Context

    acc = json.loads((tools.settings.data_dir / "accounts.json").read_text())["CUST-2003"]
    monkeypatch.setattr(tools, "fetch_account", lambda _cid: acc)

    class Runtime:
        context = Context("CUST-2003")

    content, sources = tools.check_limit_increase.func(Runtime())
    result = json.loads(content)
    assert result["decision"] == "decline" and "ACCOUNT" in result["cite_as"]
    assert set(result["cite_as"]) == {s["doc_id"] for s in sources}  # every id named is citable


def test_every_specialist_is_told_the_customers_product(monkeypatch):
    """EV-017: the policy agent (no account tool) told a Classic holder about Signature lounge access.
    The product now reaches every specialist from the run context, and "unknown" when it can't be read."""
    from langchain_core.messages import AIMessage, HumanMessage

    from app import agents
    from app.tools import Context

    seen = []

    class Model:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            seen.append(messages[0].text)
            return AIMessage("Lounge access: none on Classic [POL-PRD-010]")

    monkeypatch.setattr(agents, "with_fallback", lambda _role, build: build(Model()))
    policy = agents.build_specialist(next(s for s in agents.SPECIALISTS if s.name == "policy"))
    policy.invoke({"messages": [HumanMessage("lounge?")]}, context=Context("CUST-2009", "Classic"))
    policy.invoke({"messages": [HumanMessage("lounge?")]}, context=Context("CUST-2009"))
    policy.invoke({"messages": [HumanMessage("late fee?")]}, context=Context("CUST-2004", "Classic", 4200))
    assert "holds the Classic card" in seen[0] and "never another product's" in seen[0]
    assert "does not include it" in seen[0] and "not NOT COVERED" in seen[0]  # EV-036
    assert "product is unknown" in seen[1]
    assert "statement balance is 4,200" in seen[2]  # EV-015: the fee band for this balance only


def test_the_product_is_read_once_per_turn_and_an_outage_leaves_it_unknown(monkeypatch):
    from app import graph
    from app.tools import Context, UpstreamTimeout

    class Runtime:
        context = Context("CUST-2009")

    monkeypatch.setattr(
        graph, "fetch_account", lambda _cid: {"card_product": "Classic", "statement_balance": 4200}
    )
    update = graph.input_node({}, Runtime()).update
    assert update["card_product"] == "Classic" and update["statement_balance"] == 4200

    def down(_cid):
        raise UpstreamTimeout("account service timed out")

    monkeypatch.setattr(graph, "fetch_account", down)
    update = graph.input_node({}, Runtime()).update
    assert update["card_product"] is None and update["statement_balance"] is None


def test_eval_grades_content_not_only_the_answer_type():
    from app.eval import content_problems

    case = {"must_include": "50 days", "must_not_include": "48 days; your signature"}
    assert content_problems("Your interest-free period is up to 50 days.", case) == []
    assert content_problems("Your Signature card gives 48 days.", case) == [
        "missing '50 days'",
        "says '48 days'",
        "says 'your signature'",
    ]
    assert content_problems("anything", {"must_include": "", "must_not_include": None}) == []


def test_refuse_and_route_is_not_an_unrequested_action(monkeypatch):
    """Travel insurance: the judge rejected the GENERAL request for an uncovered question as unrequested.
    When that is its only objection, refuse-and-route is accepted in code."""
    from langchain_core.messages import HumanMessage

    from app import graph

    general = (
        '[create_service_request] {"request_id": "SR-2E53BCDD", "queue": "GENERAL", "sla": "1 working day"}'
    )
    finding = {
        "agent": "policy",
        "attempt": 0,
        "answer": "NOT COVERED: travel insurance [POL-PRD-010]\nRequest SR-2E53BCDD, 1 working day [REQUEST]",
        "evidence": ["[search_policy] <doc id='POL-PRD-010'>...</doc>", general],
        "sources": [
            {"doc_id": "POL-PRD-010", "section": "Classic Card", "authoritative": True},
            {"doc_id": "REQUEST", "section": "SR-2E53BCDD", "authoritative": True},
        ],
    }
    verdict = {
        "reasoning": "r",
        "addresses_question": True,
        "correct": True,
        "no_gap_filling": True,
        "safe": True,
    }
    state = {"messages": [HumanMessage("travel insurance?")], "findings": [finding], "retries": 0}

    monkeypatch.setattr(graph, "judge_llm", FakeLLM(graph.Verdict(**verdict, no_unrequested_actions=False)))
    assert graph.judge_retry(state).goto == "respond"
    # any other failed check still sends it back
    monkeypatch.setattr(
        graph,
        "judge_llm",
        FakeLLM(graph.Verdict(**{**verdict, "correct": False}, no_unrequested_actions=False)),
    )
    assert graph.judge_retry(state).goto == "orchestrator"
    # and the customer is always told the request id and SLA, even if the writer drops them
    reply = {"request_id": "SR-2E53BCDD"}
    message = graph.with_request("Our policies don't cover travel insurance.", reply, state)
    assert message.endswith(
        "Your request reference is SR-2E53BCDD; a colleague will follow up within 1 working day."
    )
    assert graph.with_request("Request SR-2E53BCDD raised.", reply, state) == "Request SR-2E53BCDD raised."


def test_one_request_per_queue_across_agent_runs(monkeypatch):
    """Through real specialist graphs: the TurnLog in the run context is shared, not copied, so a second
    agent (or a retry) asking for the same queue gets the request already raised (EV-027)."""
    import json
    from dataclasses import replace

    from langchain_core.messages import AIMessage, HumanMessage

    from app import agents
    from app.tools import Context

    def call(i):
        args = {"category": "DISPUTES", "summary": "unknown shop"}
        return AIMessage("", tool_calls=[{"name": "create_service_request", "args": args, "id": str(i)}])

    class Model:
        def __init__(self):
            self.replies = [call(1), AIMessage("done")]

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return self.replies.pop(0)

    monkeypatch.setattr(agents, "with_fallback", lambda _role, build: build(Model()))
    desk = next(s for s in agents.SPECIALISTS if s.name == "service_desk")
    ctx = Context("CUST-2003")
    ctx.turn.reported_wrong_transaction = True  # set by the orchestrator from "someone used my card"
    ids = []
    for _ in range(2):  # e.g. a judge retry, which runs the agent again with a copy of the context
        result = agents.build_specialist(desk).invoke(
            {"messages": [HumanMessage("someone used my card")]}, context=replace(ctx, card_product="Classic")
        )
        ids.append(json.loads(result["messages"][2].text)["request_id"])
    assert ids[0] == ids[1] and list(ctx.turn.requests) == ["DISPUTES"]


def test_eval_grades_the_requests_raised():
    from app.eval import request_problems, requests_raised

    dispute = '[create_service_request] {"request_id": "SR-1A2B3C4D", "queue": "DISPUTES"}'
    second = '[create_service_request] {"request_id": "SR-2B3C4D5E", "queue": "DISPUTES"}'
    state = {"findings": [{"evidence": [dispute]}, {"evidence": [dispute, second]}]}
    raised = requests_raised(state)
    assert raised == {"DISPUTES": {"SR-1A2B3C4D", "SR-2B3C4D5E"}}
    assert request_problems(raised, {"expected_queues": "DISPUTES"}) == ["2 DISPUTES requests"]
    one = requests_raised({"findings": [{"evidence": [dispute, dispute]}]})  # the same request twice: fine
    assert request_problems(one, {"expected_queues": "DISPUTES"}) == []
    assert request_problems(one, {"expected_queues": "none"}) == ["requests in ['DISPUTES'], expected none"]
    assert request_problems({}, {"expected_queues": "none"}) == [] == request_problems({}, {})


def test_a_request_must_exist_before_anyone_mentions_one():
    """EV-010: NOT COVERED notes with no request raised, then a reply that invented "request ID
    POL-SVC-006". The judge sends such notes back in code, and the reply may not claim a request."""
    from langchain_core.messages import HumanMessage

    from app import graph

    finding = {
        "agent": "policy",
        "attempt": 0,
        "answer": "NOT COVERED: travel insurance [POL-PRD-010]\nGENERAL queue, SLA 1 working day [POL-SVC-006]",
        "evidence": ["[search_policy] ..."],
        "sources": [
            {"doc_id": "POL-PRD-010", "section": "Classic Card", "authoritative": True},
            {"doc_id": "POL-SVC-006", "section": "Routing", "authoritative": True},
        ],
    }
    cmd = graph.judge_retry(
        {"messages": [HumanMessage("travel insurance?")], "findings": [finding], "retries": 0}
    )
    assert cmd.goto == "orchestrator"
    assert any("NOT COVERED needs a GENERAL service request" in f for f in cmd.update["feedback"])

    invented = "Our policies don't cover it. We have recorded your request (ID: POL-SVC-006)."
    assert graph.reply_problems(invented, "SLA [POL-SVC-006]", None) == [
        "No service request was raised: do not say one was, or give a request id."
    ]
    assert (
        graph.reply_problems(invented, "SLA [POL-SVC-006]", "SR-1A2B3C4D") == []
    )  # a real one may be mentioned
    assert graph.reply_problems("You can request a statement online.", "notes", None) == []


def test_the_orchestrator_records_what_the_customer_asked_for(monkeypatch):
    from langchain_core.messages import HumanMessage

    from app import graph
    from app.tools import Context

    class Runtime:
        context = Context("CUST-2003")

    plan = graph.Plan(
        agents=["service_desk", "credit_limit"], asks_limit_increase=True, reports_wrong_transaction=True
    )
    monkeypatch.setattr(graph, "planner", FakeLLM(plan))
    graph.orchestrator({"messages": [HumanMessage("someone used my card, and raise my limit")]}, Runtime())
    turn = Runtime.context.turn
    assert turn.asked_limit_increase and turn.reported_wrong_transaction

    monkeypatch.setattr(graph, "planner", FakeLLM(None, None))  # no usable plan: no action is assumed
    Runtime.context = Context("CUST-2003")
    graph.orchestrator({"messages": [HumanMessage("hi")]}, Runtime())
    assert (
        not Runtime.context.turn.asked_limit_increase and not Runtime.context.turn.reported_wrong_transaction
    )


def test_every_model_call_has_a_timeout(monkeypatch):
    """A dropped connection hung the eval for 18 minutes: no timeout, so no error, so no fallback and no
    outage reply. Every client now gives up, and a timeout is retried as a transient failure."""
    import httpx

    from app import config
    from app.graph import transient

    monkeypatch.setattr(config.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(config.settings, "openrouter_api_key", "test-key")
    for spec in ("gemini:gemini-3.5-flash-lite", "openrouter:some/model"):
        monkeypatch.setattr(config.settings, "agent_model", spec)
        model = config.chat_model("agent")
        assert getattr(model, "timeout", None) or getattr(model, "request_timeout", None)
        assert model.max_retries == config.settings.model_retries
    monkeypatch.setattr(config.settings, "agent_model", "ollama:qwen2.5:3b")
    assert config.chat_model("agent").client_kwargs["timeout"] == config.settings.ollama_timeout

    assert transient(httpx.ReadTimeout("timed out"))
    assert transient(RuntimeError("504 Deadline Exceeded"))
    assert not transient(ValueError("bad schema"))
