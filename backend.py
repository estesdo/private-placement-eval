"""LangGraph workflow: adversarial Bull/Bear analysts -> Referee synthesis.

Pattern: parallelization (sectioning) + evaluator/synthesizer. Bull and Bear are
independent, isolated subtasks that run concurrently (true wall-clock overlap via
async nodes + ainvoke); the Referee is a fixed-join aggregator-judge. Each analyst
node is itself a tool-using agent (server-side `web_search` via the Responses API).

Key implementation notes (corrections to the original spec):
- Fan-out is done with two edges from START (not two set_entry_point calls).
- File inputs use the Responses API (`use_responses_api=True` +
  `{"type": "input_file", "file_id": ...}` content blocks).
- Reasoning models take `reasoning_effort`, not `temperature`.
- Document blocks are placed *before* role text so the shared ~130K doc-token
  prefix is eligible for prompt caching across nodes (best-effort).
"""

from __future__ import annotations

import ast
import datetime
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

import config
import telemetry


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    file_ids: list[str]
    analyst_outputs: Annotated[list[AIMessage], operator.add]  # thread-safe append
    final_report: str
    deal_score: float
    audit_log: Annotated[list[str], operator.add]
    node_usage: Annotated[list[dict[str, Any]], operator.add]
    web_search_queries: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_skill(name: str) -> str:
    """Load a skill prompt, preferring a gitignored .local.md override.

    This is what keeps proprietary content out of the public repo while letting
    a clean clone still build on the committed generic prompt.
    """
    local = config.PROMPTS_DIR / f"{name}.local.md"
    base = config.PROMPTS_DIR / f"{name}.md"
    path = local if local.exists() else base
    return path.read_text()


def _now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _make_llm(model: str, effort: str) -> ChatOpenAI:
    """Reasoning model on the Responses API (required for file inputs).

    The two analysts fan out in parallel, so their large requests can briefly
    exceed the per-minute token cap (TPM). 429s are transient — the window resets
    within seconds — so we let the SDK retry with backoff honoring `retry-after`.
    """
    return ChatOpenAI(
        model=model,
        use_responses_api=True,
        reasoning_effort=effort,
        max_retries=config.MAX_RETRIES,
        timeout=config.REQUEST_TIMEOUT_S,
    )


def _doc_blocks(file_ids: list[str]) -> list[dict[str, Any]]:
    """Document blocks FIRST (shared prefix -> cache-eligible across nodes)."""
    return [{"type": "input_file", "file_id": fid} for fid in file_ids]


def message_text(msg: Any) -> str:
    """Extract clean markdown text from a message whose content may be a list.

    The Responses API returns content as typed blocks (reasoning, text, ...);
    naive str() of that list produces an unreadable Python repr. This pulls the
    text blocks and joins them, falling back gracefully.
    """
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in ("text", "output_text") or isinstance(block.get("text"), str):
                    parts.append(block.get("text", ""))
    text = "\n".join(p for p in parts if p).strip()
    return text or (content if isinstance(content, str) else str(content))


def to_markdown(value: Any) -> str:
    """Render-safe markdown extraction, tolerant of legacy/odd storage.

    Handles three cases: a clean string, a live list of content blocks, and a
    string that is actually the repr of a content-block list (how pre-fix runs
    were persisted). The last is recovered via literal_eval so old runs still
    display cleanly instead of dumping a Python object.
    """
    if isinstance(value, list):
        return message_text(value)
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("[") and "'type'" in s and "'text'" in s:
            try:
                blocks = ast.literal_eval(s)
                recovered = message_text(blocks)
                if recovered:
                    return recovered
            except (ValueError, SyntaxError):
                pass
        return value
    return str(value)


def _extract_web_activity(response: AIMessage) -> dict[str, Any]:
    """Recursively surface web_search activity: query count, queries, cited URLs.

    Built-in tool-call shapes vary across API/library versions, so this walks the
    whole response (content blocks, additional_kwargs, response_metadata) and
    collects evidence wherever it appears, degrading to empties rather than failing.
    """
    queries: list[str] = []
    urls: list[str] = []
    seen: set[str] = set()
    calls = 0

    def walk(obj: Any) -> None:
        nonlocal calls
        if isinstance(obj, dict):
            t = str(obj.get("type", ""))
            if "web_search" in t:
                calls += 1
                action = obj.get("action") or {}
                q = action.get("query") or obj.get("query")
                if q:
                    queries.append(str(q))
            if t == "url_citation" or ("url" in obj and "title" in obj):
                u = obj.get("url")
                if u and u not in seen:
                    seen.add(u)
                    urls.append(str(u))
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for src in (
        getattr(response, "additional_kwargs", {}),
        getattr(response, "response_metadata", {}),
        getattr(response, "content", None),
    ):
        walk(src)
    return {"calls": calls, "queries": queries, "urls": urls}


def _parse_score(text: str) -> float | None:
    m = re.search(r"DEAL_SCORE:\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else None


# --------------------------------------------------------------------------- #
# Analyst nodes (parallel, tool-using)
# --------------------------------------------------------------------------- #
async def _analyst(state: AgentState, *, skill_file: str, label: str, emoji: str):
    start = datetime.datetime.now()
    logs = [f"[{_now()}] {emoji} {label} initialized; reading offering docs..."]

    llm = _make_llm(config.ANALYST_MODEL, config.ANALYST_EFFORT)
    llm = llm.bind_tools([{"type": "web_search"}])  # server-side built-in tool

    content = _doc_blocks(state["file_ids"])
    content.append(
        {
            "type": "input_text",
            "text": (
                "Analyze these raw offering documents against your evaluation "
                "framework. Use web search to validate market/sponsor claims "
                "where useful. Cite every figure with its page."
            ),
        }
    )

    response: AIMessage = await llm.ainvoke(
        [SystemMessage(content=load_skill(skill_file)), HumanMessage(content=content)]
    )
    response.name = label

    usage = telemetry.extract_usage(response, config.ANALYST_MODEL)
    usage["node"] = label
    latency = (datetime.datetime.now() - start).total_seconds()
    usage["latency_s"] = round(latency, 1)

    web = _extract_web_activity(response)
    logs.append(
        f"[{_now()}] 🔎 {label} web search: {web['calls']} call(s), "
        f"{len(web['urls'])} source(s) cited."
    )
    for q in web["queries"]:
        logs.append(f"[{_now()}]    ↳ query: {q}")
    for u in web["urls"]:
        logs.append(f"[{_now()}]    ↳ source: {u}")
    logs.append(
        f"[{_now()}] ✅ {label} done ({latency:.0f}s, "
        f"{usage['output_tokens']} out tok, {usage['cached_pct']}% cached)."
    )
    # Tag entries with the node so the audit can attribute them.
    web_entries = [f"{label} query: {q}" for q in web["queries"]]
    web_entries += [f"{label} source: {u}" for u in web["urls"]]
    return {
        "analyst_outputs": [response],
        "audit_log": logs,
        "node_usage": [usage],
        "web_search_queries": web_entries,
    }


async def bull_analyst_node(state: AgentState):
    return await _analyst(
        state, skill_file="bull_analyst_skills",
        label="Bull_Analyst", emoji="🐂",
    )


async def bear_analyst_node(state: AgentState):
    return await _analyst(
        state, skill_file="bear_analyst_skills",
        label="Bear_Analyst", emoji="🐻",
    )


# --------------------------------------------------------------------------- #
# Referee node (synthesis + scoring; sees docs but no web search)
# --------------------------------------------------------------------------- #
async def referee_node(state: AgentState):
    start = datetime.datetime.now()
    logs = [f"[{_now()}] ⚖️ Referee adjudicating Bull vs. Bear against the source..."]

    llm = _make_llm(config.REFEREE_MODEL, config.REFEREE_EFFORT)

    briefs = "\n\n".join(
        f"## {m.name} BRIEF\n\n{message_text(m)}" for m in state["analyst_outputs"]
    )
    content = _doc_blocks(state["file_ids"])  # docs first (cache-eligible)
    content.append(
        {
            "type": "input_text",
            "text": (
                "Below are the two analyst briefs. Cross-examine them against the "
                "offering documents above, resolve conflicts citing pages, and "
                "produce the executive memo with the DEAL_SCORE line.\n\n" + briefs
            ),
        }
    )

    response: AIMessage = await llm.ainvoke(
        [SystemMessage(content=load_skill("referee_scorer_skills")), HumanMessage(content=content)]
    )
    memo = message_text(response)
    score = _parse_score(memo)

    usage = telemetry.extract_usage(response, config.REFEREE_MODEL)
    usage["node"] = "Referee"
    latency = (datetime.datetime.now() - start).total_seconds()
    usage["latency_s"] = round(latency, 1)

    logs.append(
        f"[{_now()}] ✅ Referee done ({latency:.0f}s, score={score}, "
        f"{usage['cached_pct']}% cached)."
    )
    return {
        "final_report": memo,
        "deal_score": score,
        "audit_log": logs,
        "node_usage": [usage],
    }


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("bull_analyst", bull_analyst_node)
    g.add_node("bear_analyst", bear_analyst_node)
    g.add_node("referee", referee_node)

    # True parallel fan-out: both analysts start from START (NOT set_entry_point x2).
    g.add_edge(START, "bull_analyst")
    g.add_edge(START, "bear_analyst")
    # Fan-in: referee waits for both, then ends.
    g.add_edge("bull_analyst", "referee")
    g.add_edge("bear_analyst", "referee")
    g.add_edge("referee", END)
    return g.compile()


GRAPH = build_graph()


async def arun(file_ids: list[str]) -> AgentState:
    """Run the full workflow; analysts execute concurrently via ainvoke."""
    initial: AgentState = {
        "file_ids": file_ids,
        "analyst_outputs": [],
        "audit_log": [],
        "node_usage": [],
        "web_search_queries": [],
    }
    return await GRAPH.ainvoke(initial)
