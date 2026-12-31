from typing import Literal, TypedDict
from uuid import uuid4
import re
import torch
from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph import StateGraph, START, END

from database import history_tool
from retrieval import db_adapter, encode_texts, research_tool, routing_model, route_with_fallback

class RequestState(TypedDict):
    query: str
    user: str
    case: str
    route: str
    evidence: list[dict]
    history: list[dict]
    answer: dict
    trace: list[dict]
    correlation_id: str

def new_state(query, user, case_id):
    return RequestState(query=query, user=user, case=case_id, route="", evidence=[],
                        history=[], answer={}, trace=[], correlation_id=uuid4().hex)

def trace_step(state, step, **metadata):
    event = {"correlation_id": state["correlation_id"], "step": step,
             "metadata": metadata}
    return state["trace"] + [event]

def permission_node(state):
    case = db_adapter.get_case(state["user"], state["case"])
    decision = "allow" if case else "deny"
    return {"route": decision, "trace": trace_step(state, "permission", decision=decision)}


tool_map = {"history": ("history",), "research": ("research",),
            "both": ("history", "research"), "clarify": (), "unsupported": ()}

def route_node(state):
    query = state["query"]
    with torch.no_grad():
        features = torch.from_numpy(encode_texts([query]))
        probabilities = routing_model(features).softmax(dim=1)[0]
        confidence, index = probabilities.max(dim=0)
    route = route_with_fallback(index.item(), confidence.item())
    return {"route": route, "trace": trace_step(state, "route", route=route,
                                                       confidence=round(confidence.item(), 6))}

class CitedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)

class ExtractiveAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["general", "rag", "both"]
    abstained: bool
    message: str
    claims: list[CitedClaim]
    private_history: list[dict]

def extract_answer(mode, query, evidence, history):
    private = history if mode == "both" else []
    if mode == "general":
        return ExtractiveAnswer(mode=mode, abstained=True, claims=[], private_history=[],
                               message="The extractive baseline cannot generate a free-form answer.")
    terms = set(re.findall(r"[a-z]+", query.lower())) - {"the", "a", "an", "for", "of", "to", "and", "in"}
    candidates = []
    for passage in evidence:
        if passage.get("untrusted") or "chunk_id" not in passage:
            continue
        for line in passage["content"].splitlines():
            quote = line.strip()
            words = set(re.findall(r"[a-z]+", quote.lower()))
            if len(words) >= 4 and len(quote) <= 300 and terms & words:
                candidates.append((len(terms & words), quote, passage["chunk_id"]))
    if not candidates:
        return ExtractiveAnswer(mode=mode, abstained=True, claims=[], private_history=private,
                               message="No supporting passage was found.")
    _, quote, citation_id = max(candidates, key=lambda row: row[0])
    claim = CitedClaim(text=quote, quote=quote, citation_ids=[citation_id])
    return ExtractiveAnswer(mode=mode, abstained=False, message="Extracted evidence.",
                           claims=[claim], private_history=private)

def validate_citations(claims, sources, extractive=False):
    if not claims:
        return False, "no claims"
    for claim in claims:
        ids = claim.get("citation_ids", [])
        quote = claim.get("quote", "")
        if not ids:
            return False, "missing citation"
        if any(cid not in sources for cid in ids):
            return False, "unknown citation ID"
        if not quote.strip() or any(quote not in sources[cid] for cid in ids):
            return False, "quote not found"
        if extractive and claim["text"] != quote:
            return False, "claim differs from quote"
    return True, "valid"

def deny_node(state):
    return {"answer": {"abstained": True, "message": "Access denied.", "claims": []},
            "trace": trace_step(state, "deny")}

def history_node(state):
    rows = history_tool(db_adapter, state)
    return {"history": rows, "trace": trace_step(state, "history", count=len(rows))}

def research_node(state):
    evidence = research_tool(state)
    return {"evidence": evidence, "trace": trace_step(state, "research", count=len(evidence))}

def generate_node(state):
    route = state["route"]
    if route in ("clarify", "unsupported"):
        message = {"clarify": "Please clarify your request.", "unsupported": "Request not supported."}
        answer = ExtractiveAnswer(mode="general", abstained=True, message=message[route],
                                  claims=[], private_history=[])
    elif route == "history":
        answer = ExtractiveAnswer(mode="general", abstained=True, message="Private history only.",
                                  claims=[], private_history=state["history"])
    else:
        mode = "both" if route == "both" else "rag"
        answer = extract_answer(mode, state["query"], state["evidence"], state["history"])
    return {"answer": answer.model_dump(), "trace": trace_step(state, "generate", mode=answer.mode)}

def validation_node(state):
    answer = ExtractiveAnswer.model_validate(state["answer"])
    sources = {c["chunk_id"]: c["content"] for c in state["evidence"]}
    if answer.abstained:
        valid = not answer.claims
    else:
        valid, _ = validate_citations(state["answer"]["claims"], sources, extractive=True)
    if not valid:
        answer = ExtractiveAnswer(mode="general", abstained=True, message="Invalid citation.",
                                  claims=[], private_history=[])
    return {"answer": answer.model_dump(), "trace": trace_step(state, "validate", valid=valid)}

def next_tool(state):
    tools = tool_map[state["route"]]
    return tools[0] if tools else "generate"

builder = StateGraph(RequestState)
for name, node in [("permission", permission_node), ("deny", deny_node), ("route", route_node),
                   ("history", history_node), ("research", research_node),
                   ("generate", generate_node), ("validate", validation_node)]:
    builder.add_node(name, node)
builder.add_edge(START, "permission")
builder.add_conditional_edges("permission", lambda s: s["route"], {"allow": "route", "deny": "deny"})
builder.add_edge("deny", END)
builder.add_conditional_edges("route", next_tool, ["history", "research", "generate"])
builder.add_conditional_edges("history", lambda s: "research" if s["route"] == "both" else "generate",
                              ["research", "generate"])
builder.add_edge("research", "generate")
builder.add_edge("generate", "validate")
builder.add_edge("validate", END)
answer_graph = builder.compile()
