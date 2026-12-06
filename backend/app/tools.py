"""The two supplied tools (contracts fixed by data/tools.md) and the LangChain tools the agent uses.

The customer id comes from the request context, never from the model, so the agent can only
see and act on the customer it is talking to.
"""

import calendar
import json
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import ToolException

from app import rag
from app.config import settings


# ---------------------------------------------------------------- supplied tools (data/tools.md)
class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


def routing_table() -> dict[str, int]:
    """{queue: sla_hours}, read from POL-SVC-006 itself. One working day = 8 hours (assumption)."""
    text = " ".join((settings.corpus_dir / "POL-SVC-006_service_request_routing.md").read_text().split())
    table = {
        q: int(n) * (1 if unit.startswith("hour") else 8)
        for q, n, unit in re.findall(r"-> ([A-Z_]+), SLA (\d+) (hours?|working days?)", text)
    }
    table["GENERAL"] = 8  # "routed to GENERAL and must be reviewed by a human within 1 working day"
    return table


def sla_terms() -> dict[str, str]:
    """{queue: SLA as POL-SVC-006 words it}, e.g. "3 working days". This is what the customer is told:
    sla_hours (the fixed tool contract) converts working days to hours, and "24 hours" would promise
    something the policy does not."""
    text = " ".join((settings.corpus_dir / "POL-SVC-006_service_request_routing.md").read_text().split())
    terms = dict(re.findall(r"-> ([A-Z_]+), SLA (\d+ (?:hours?|working days?))", text))
    terms["GENERAL"] = "1 working day"
    return terms


def get_account_state(customer_id: str) -> dict:
    time.sleep(0.4)  # "Simulates a 400ms latency."
    if random.random() < settings.upstream_failure_rate:  # "Fails with UpstreamTimeout roughly 1 call in 12."
        raise UpstreamTimeout("account service timed out")
    accounts = json.loads((settings.data_dir / "accounts.json").read_text())
    if customer_id not in accounts:
        raise CustomerNotFound(customer_id)
    return accounts[customer_id]


def fetch_account(customer_id: str) -> dict:
    """get_account_state with retries: it times out ~1 call in 12 by design (TOOL_RETRIES in .env).
    After the last retry the UpstreamTimeout fails the agent (it is not handed to the model, see
    agents.MODEL_FIXABLE), and the graph's error handler gives the customer a fixed, designed reply."""
    for attempt in range(settings.tool_retries + 1):
        try:
            return get_account_state(customer_id)
        except UpstreamTimeout:
            if attempt == settings.tool_retries:
                raise
            time.sleep(0.1 * 2**attempt)  # 0.1 s, 0.2 s, ...
    raise AssertionError("unreachable")


def raise_service_request(customer_id: str, category: str, summary: str) -> dict:
    table = routing_table()
    if category not in table:
        raise InvalidCategory(category)
    return {
        "request_id": f"SR-{uuid.uuid4().hex[:8].upper()}",
        "queue": category,
        "sla_hours": table[category],
    }


# ---------------------------------------------------------------- credit-limit rules (deterministic)
def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def assess_limit_increase(acc: dict, today: date, asked_increase: bool = True) -> dict:
    """Policy gates for a limit increase. The agent can never approve: the best outcome is 'refer'."""
    declines, notes = [], []
    if acc["open_dispute"]:
        declines.append("AA04: an unresolved dispute is open on the account (POL-CRD-001 s.3, POL-SVC-005).")
    if acc["vulnerable_flag"]:
        declines.append(
            "No code: the customer is flagged vulnerable; decline regardless of score or affordability, "
            "and include no sales or cross-sell content (POL-CON-004)."
        )
    if acc["last_limit_increase_date"]:
        bar_ends = add_months(date.fromisoformat(acc["last_limit_increase_date"]), 6)
        if today < bar_ends:
            declines.append(
                f"AA05: last increase on {acc['last_limit_increase_date']} is inside the 6-month bar "
                f"(POL-CRD-001 s.3 prevails over POL-CRD-011); next request possible from {bar_ends}."
            )
    years = {"high": 2, "medium": 8, "low": 10}[acc["kyc_risk_band"]]
    kyc_due = add_months(date.fromisoformat(acc["kyc_last_done"]), 12 * years)
    if (today - kyc_due).days > 90:
        declines.append(f"AA06: re-KYC was due {kyc_due} and is overdue by more than 90 days (POL-KYC-008).")
    if acc["months_repayment_history"] < 6:
        notes.append(
            f"Thin file: any increase capped at 1.25x the limit ({int(acc['current_limit'] * 1.25)}) "
            "and must go to a credit officer (POL-CRD-003 s.5)."
        )
    if acc["avg_utilisation_3m"] < 0.40:
        notes.append("Average utilisation is below the 40% eligibility criterion (POL-CRD-001 s.1).")
    if acc["behavioural_score"] < 620:
        notes.append("An internal criterion is not met. Never mention or hint at any score.")
    notes.append(
        f"Maximum revised limit by multiple: 2.0x = {int(acc['current_limit'] * 2)} (POL-CRD-001 s.2)."
    )
    # The highest limit the rules allow, computed here so the model never does the arithmetic (EV-029):
    # thin file caps at 1.25x (POL-CRD-003 s.5), otherwise 2.0x, and the 4.0x-income cap (POL-CRD-001
    # s.2) can only lower it once income is assessed.
    thin = acc["months_repayment_history"] < 6
    highest = None if declines else int(acc["current_limit"] * (1.25 if thin else 2))
    if declines:
        next_step = "Explain the decline reasons in plain language. Do not raise a request."
    elif asked_increase:
        # Whether they asked is decided once per turn by the orchestrator's structured output, not by the
        # model reading this: wording it in the prompt fixed EV-020 and broke EV-005.
        next_step = (
            "The customer asked for an increase and only a credit officer can decide: raise one CREDIT_OPS "
            "service request and give its id and SLA."
        )
    else:
        next_step = (
            "The customer did not ask for an increase: give highest_possible_limit as the most they could be "
            "considered for, say a credit officer decides, and do not raise a request."
        )
    return {
        "decision": "decline" if declines else "refer",
        "decline_reasons": declines,
        "highest_possible_limit": highest,
        "highest_possible_limit_basis": None
        if declines
        else (
            "1.25x the current limit, thin file (POL-CRD-003 s.5)"
            if thin
            else "2.0x the current limit (POL-CRD-001 s.2), subject to 4.0x assessed monthly income"
        ),
        "notes": notes,
        "next_step": next_step,
    }


# ---------------------------------------------------------------- LangChain tools
# Every tool returns (content, sources): the model reads the content; the sources travel in the
# ToolMessage's artifact, through the graph state, to the citation check and the frontend.
# A source is {"doc_id", "section", "authoritative"}. Account data is cited as ACCOUNT and a raised
# service request as REQUEST.
REQUEST_LOCK = threading.Lock()  # parallel agents run in threads; requests are rare, so one lock is enough


@dataclass
class TurnLog:
    """What this turn has already done, shared by every agent: the parallel ones, and the re-runs after a
    judge retry (dataclasses.replace copies the Context but keeps this same object). It makes service
    requests idempotent per (customer, queue, turn): EV-027 raised two dispute requests for one
    transaction, one from each of two agents."""

    requests: dict[str, dict] = field(default_factory=dict)  # queue -> the request raised in it
    limit_decision: str | None = None  # check_limit_increase's decision this turn
    # What the customer asked for, from the orchestrator's structured output (graph.orchestrator). The
    # tools that act refuse without it, so the model cannot take an action the customer did not ask for.
    asked_limit_increase: bool = False
    reported_wrong_transaction: bool = False


@dataclass
class Context:
    customer_id: str
    # The customer's card product, read once per turn by the graph (graph.input_node) so that every
    # specialist answers product-specific terms for this product only (EV-008, EV-016, EV-017).
    # None when the account service is down: agents then must not assume a product.
    card_product: str | None = None
    # The statement balance, for fees that depend on it (late fee bands, EV-015): the policy specialist
    # cannot see the account. None when the account service is down.
    statement_balance: int | None = None
    turn: TurnLog = field(default_factory=TurnLog)  # one per graph run, i.e. per customer message


def source(doc_id: str, section: str, authoritative: bool = True) -> dict:
    return {"doc_id": doc_id, "section": section, "authoritative": authoritative}


ACCOUNT = source("ACCOUNT", "Your account record")


@tool(response_format="content_and_artifact")
def search_policy(query: str) -> tuple[str, list[dict]]:
    """Search the bank's policy documents (fees, limits, disputes, KYC, products, routing, disclosures).
    Returns the matching sections with their document ids. Cite those ids."""
    out, sources = [], []
    for d in rag.search(query):
        meta = d.metadata  # doc_id, section, authoritative: set at ingestion (rag.load_chunks)
        label = "" if meta["authoritative"] else " [NOT POLICY: informal notes, never rely on them]"
        out.append(
            f"<doc id='{meta['doc_id']}' section='{meta['section']}'{label}>\n{d.page_content}\n</doc>"
        )
        sources.append(source(meta["doc_id"], meta["section"], meta["authoritative"]))
    return "\n\n".join(out), sources


@tool(response_format="content_and_artifact")
def lookup_account(runtime: ToolRuntime[Context]) -> tuple[str, list[dict]]:
    """Get the current customer's account record: card product, current credit limit, statement
    balance, minimum due, due date, card-year spend, open dispute, KYC dates. Use it for any question
    about the customer's own figures. Policy thresholds (such as the spend that waives a fee) are not in
    the account: search the policy for them and compare. Amounts are in rupees. Cite this data as [ACCOUNT]."""
    try:
        acc = fetch_account(runtime.context.customer_id)
    except CustomerNotFound:
        return json.dumps({"error": "customer not found"}), []
    # The internal score is never shown to the model, so it cannot be disclosed.
    return json.dumps({k: v for k, v in acc.items() if k != "behavioural_score"}), [ACCOUNT]


@tool(response_format="content_and_artifact")
def check_limit_increase(runtime: ToolRuntime[Context]) -> tuple[str, list[dict]]:
    """Run the bank's credit-limit rules for the current customer. Use it when the customer asks to
    increase or change their limit, or how high their limit could go (it returns highest_possible_limit);
    never to answer what the current limit is. The result is final: explain
    it and follow its next_step, never override it. Cite it with the ids in its cite_as field."""
    try:
        acc = fetch_account(runtime.context.customer_id)
    except CustomerNotFound:
        return json.dumps({"error": "customer not found"}), []
    turn = runtime.context.turn
    result = assess_limit_increase(acc, settings.today, asked_increase=turn.asked_limit_increase)
    turn.limit_decision = result["decision"]  # gates a CREDIT_OPS request
    # The rules quote the policies they apply: those ids may be cited, plus the account.
    cited = list(dict.fromkeys(re.findall(r"POL-[A-Z]+-\d+", json.dumps(result))))
    # Named in the result, as the other tools name theirs: without it the model invents an id for the
    # decision ([CREDIT_OPS], [check_limit_increase]) and the citation check rejects it (EV-002).
    result = {**result, "cite_as": [*cited, "ACCOUNT"]}
    return json.dumps(result), [ACCOUNT, *(source(d, "Credit-limit rules") for d in cited)]


# The queues of POL-SVC-006, as each request tool describes them to the model.
QUEUES = {
    "CARDS_URGENT": "card block or replacement (a lost, stolen, damaged or compromised card; not a card "
    "that has not arrived yet)",
    "DISPUTES": "transaction dispute or unrecognised transaction",
    "SELFSERVE": "statement or certificate",
    "CREDIT_OPS": "limit change, only after check_limit_increase decided refer",
    "PAYMENTS": "standing instruction change",
    "COMPLAINTS": "complaint",
    "GENERAL": "anything else, including questions the policies do not answer",
}

REQUEST_RULES = """Raise a service request so a colleague follows up. Returns the request id and its SLA.

Raise one only when (a) the customer asks for something only a colleague can do, (b) a tool result's \
next_step says to, or (c) the policies do not answer their question. Never raise one for a question \
your tools can answer, never raise a dispute unless the customer says a transaction is not theirs or \
is wrong, and raise at most one per need."""


def action_refused(category: str, turn: TurnLog) -> str | None:
    """Why a request in this queue may not be raised now, or None. Decided in code from facts of the turn:
    - CREDIT_OPS: the customer asked for an increase, and the limit rules said refer;
    - DISPUTES: the customer said a transaction is not theirs or is wrong (EV-034: a dispute raised for
      "I was charged extra abroad", which the foreign-currency markup explains)."""
    if category == "CREDIT_OPS":
        if not turn.asked_limit_increase:
            return "The customer did not ask for a limit increase: give the facts, do not raise a request."
        if turn.limit_decision == "decline":
            return "The limit rules declined: explain the decline and do not raise a request."
        if turn.limit_decision != "refer":
            return "Run check_limit_increase first: a CREDIT_OPS request needs its decision to be refer."
    if category == "DISPUTES" and not turn.reported_wrong_transaction:
        return (
            "The customer has not said a transaction is not theirs or is wrong: give the facts and say they "
            "can ask us to dispute a charge; do not raise a dispute."
        )
    return None


def service_request_tool(*queues: str):
    """A create_service_request tool that can only use these queues: each specialist gets the queues of
    its own remit, so the limit agent cannot raise a dispute, and the policy agent only GENERAL. The rest
    is enforced in code, whatever the model does:
    - one request per queue per turn: a second call returns the request already raised (TurnLog);
    - CREDIT_OPS and DISPUTES only when the customer asked for them (action_refused)."""
    queue = Literal[queues]  # type: ignore[valid-type]
    description = (
        f"{REQUEST_RULES}\n\nQueues you can use (POL-SVC-006): "
        + "; ".join(f"{q} {QUEUES[q]}" for q in queues)
        + ". If unsure, use GENERAL: guessing a category is a defect. A need outside these queues belongs "
        'to another specialist: leave it. Tell the customer the SLA in the result\'s "sla" wording. '
        "Cite the request as [REQUEST]."
    )

    @tool("create_service_request", description=description, response_format="content_and_artifact")
    def create_service_request(
        category: queue, summary: str, runtime: ToolRuntime[Context]
    ) -> tuple[str, list[dict]]:
        turn = runtime.context.turn
        with REQUEST_LOCK:
            if refused := action_refused(category, turn):
                raise ToolException(refused)
            if category in turn.requests:  # idempotent: the same request, not a second one
                result = {
                    **turn.requests[category],
                    "note": "Already raised this turn: report this request, do not raise another.",
                }
            else:
                sr = raise_service_request(runtime.context.customer_id, category, summary)
                result = {**sr, "sla": sla_terms()[sr["queue"]]}  # the policy's own wording
                turn.requests[category] = result
        request = source("REQUEST", f"{result['request_id']} · {result['queue']} · {result['sla']}")
        return json.dumps(result), [request, source("POL-SVC-006", "Service Request Routing")]

    return create_service_request
