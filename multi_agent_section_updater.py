"""
Exercise 5: Multi-Agent Supervisor.

Same notes.md, same two tools (update_section, read_section) as
section_updater.py -- but instead of one agent doing everything, three roles
split the work:

  - supervisor: talks to the user and delegates. Never touches a tool itself.
  - researcher: can only READ (notes.md sections, connected apps).
  - writer: can only WRITE (every write is gated by human approval).

Each specialist is its own compiled subgraph with its OWN private state: it
runs its whole tool loop (call a tool, read the result, call the next one...)
to completion, then hands the supervisor a single final report. The
supervisor's state only ever holds user turns, its own delegations, and those
reports -- never a specialist's intermediate tool calls or raw results.

An earlier version routed EVERY tool call back through the supervisor. One
"how many tabs are in my doc" question took ~6 tool calls, so ~12 LLM calls,
each re-sending a growing history full of raw Zapier JSON -- roughly 35-40K
tokens for one answer. With private specialist loops the supervisor runs about
three times per question and its context stays small no matter how much
digging a specialist does.

Extension: besides notes.md, the specialists can read/write the user's Google
Docs over a Zapier-hosted MCP server (streamable HTTP, not the local stdio
server from Exercise 6). Zapier exposes one FIXED meta-tool set for every
connected app rather than a tool per action, and those tools are async-only --
see _sync_wrap_mcp_tool below for why and how that's bridged into this
otherwise fully synchronous graph.
"""

import asyncio
import json
import os
import sys
from typing import Annotated, Optional

from typing_extensions import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from section_updater import ask_approval, print_trace, read_section, run_graph, update_section

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Zapier tools
# ---------------------------------------------------------------------------

# Zapier's MCP server exposes one FIXED meta-tool set for every connected app,
# not a tool per action: the model must call inspect_zapier_actions to resolve
# an enabled action's exact schema, then execute_zapier_read_action /
# execute_zapier_write_action with that resolved schema. We only bind those
# three -- the server also offers account-management tools (enable/disable
# actions, manage connections, create/delete skills) that have no business
# being handed to a notes-editing agent.


# `action` is deliberately absent here even though the server accepts it. The
# documented drill-down never needs it (no args -> selected_api -> tool_name),
# and offering both it and `tool_name` is an ambiguity the model loses: it
# passed action='google_docs_find_a_document' -- a tool_name in the action
# slot -- which matched no action key, returned 81 empty chars, and left it
# executing with no params at all. One drill-down field, no confusion.
class _InspectArgs(BaseModel):
    selected_api: Optional[str] = Field(
        None, description="One app's exact selected_api, copied from an earlier result."
    )
    tool_name: Optional[str] = Field(
        None,
        description=(
            "One action's exact tool_name, copied from an earlier result "
            "(e.g. 'google_docs_find_a_document'). Use this to get that action's "
            "parameter schema."
        ),
    )
    params: Optional[dict] = Field(
        None, description="Known parameter values, when resolving a dynamic enum."
    )
    enum_property: Optional[str] = Field(
        None,
        description=(
            "Name of a REQUIRED parameter whose schema said is_dynamic_enum, to fetch "
            "its allowed values. Never use this on an optional parameter."
        ),
    )
    enum_search: Optional[str] = Field(
        None, description="Search text to narrow a large enum_property result."
    )


class _ExecuteArgs(BaseModel):
    selected_api: str = Field(description="The app's exact selected_api, copied from an inspect result.")
    action: str = Field(description="The action key to run, copied from an inspect result.")
    tool_name: Optional[str] = Field(None, description="The action's exact tool_name, if you have it.")
    params: Optional[dict] = Field(
        None, description="Values for this action's parameters, matching its inspected schema."
    )


# Zapier's own descriptions and schemas for these three total ~14,900
# characters (~3,700 tokens) -- written for a frontier model driving Zapier's
# workflow builder, and covering trigger sampling, output schemas, enum
# pagination and per-call connection switching that none of this does. Worse,
# the prose buried the one rule that actually matters -- that selected_api and
# tool_name are FILTERS to omit, not commands -- so a model invented
# `action='list'` and burned a whole round trip on a dead end. We construct
# the StructuredTool ourselves (see _sync_wrap_mcp_tool), so the contract the
# model sees is ours to write: same tools, same wire calls, a fraction of the
# tokens.
ZAPIER_TOOL_CONTRACTS = {
    "inspect_zapier_actions": (
        _InspectArgs,
        "Look up WHAT is connected and HOW to call it. Returns read-only metadata about "
        "the tools themselves -- never the user's actual content. Three steps, in order: "
        "(1) call with NO arguments to list connected apps, each with its selected_api; "
        "(2) call with only selected_api to list that app's actions, each with its action "
        "key and tool_name; (3) call with only tool_name to get that one action's "
        "parameter schema -- you must do this before executing it, so you know which "
        "params are required. selected_api and tool_name are FILTERS, not commands: "
        "either omit them entirely, or pass a value copied character-for-character from an "
        "earlier result. Never invent one -- there is no 'list' or 'all' value.",
    ),
    "execute_zapier_read_action": (
        _ExecuteArgs,
        "Actually READ live data from a connected app -- e.g. the real text of a Google "
        "Doc. This is the only way to get the user's actual content; "
        "inspect_zapier_actions never returns it. selected_api and action must be copied "
        "character-for-character from an inspect_zapier_actions result, and params must "
        "match that action's inspected parameter schema.",
    ),
    "execute_zapier_write_action": (
        _ExecuteArgs,
        "Actually WRITE or change data in a connected app -- e.g. add text to a Google "
        "Doc. The user must approve it before it runs. selected_api and action must be "
        "copied character-for-character from an inspect_zapier_actions result, and params "
        "must match that action's inspected parameter schema.",
    ),
}


# A real Zapier result can be enormous -- "get_document_tabs_content" on one
# ordinary-sized doc came back as 2.8 MILLION characters (Google's tabs export
# includes full formatting metadata, not just text), and worse: a blind
# character cut landed entirely inside tab #1's content, so the model never saw
# that 5 more tabs existed and confidently reported "just one tab" -- a wrong
# answer that looks right. There's no way to ask Zapier for just a summary, so
# the fix has to happen on our side, after the fact.
MAX_MCP_RESULT_CHARS = 120000


def _cap(text: str, budget: int) -> str:
    return text if len(text) <= budget else text[:budget] + "...[cut]"


def _share(budget: int, count: int) -> int:
    """One child's slice of a parent's budget. There is deliberately NO minimum
    per child: a floor larger than budget//count guarantees the children
    together overflow the parent, and the parent's hard cap then truncates them
    in order -- so the LAST fields are always the casualties. On a 46-field
    Drive record that meant `userPermission` and `exportLinks` ate everything
    and `title` never survived. An equal thin slice keeps every field instead."""
    return max(budget // count, 1)


def _shrink_to_budget(obj, budget: int) -> str:
    """Recursively re-serializes obj to a STRING hard-capped at roughly
    `budget` characters at every level (not just leaves -- a child's own
    nested structure or repeated JSON-escaping can otherwise blow past the
    share it was given). Favors BREADTH over depth: a list's or dict's budget
    is split evenly across its children, so a many-item list (e.g. 6 tabs)
    keeps every item's short identifying fields (title, index, id) rather than
    one item's deep nested body crowding the rest out -- which is exactly what
    a flat character cut did. A string that looks like embedded JSON (Zapier
    nests a JSON-encoded string inside its own JSON envelope) is parsed and
    shrunk too, instead of being treated as one opaque blob."""
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped[:1] in "[{":
            try:
                parsed = json.loads(obj)
            except (json.JSONDecodeError, ValueError):
                parsed = None
            if parsed is not None:
                return _shrink_to_budget(parsed, budget)
        return _cap(obj, budget)

    if isinstance(obj, list) and obj:
        # A short list (e.g. 6 tabs) is almost certainly the identifying
        # structure we actually care about -- split the budget evenly so every
        # item survives. A LONG list (e.g. hundreds of paragraph elements
        # inside one tab's body) is the opposite: splitting evenly would give
        # each item a sliver that adds up right back to the original size.
        # Past a couple dozen items, keep just a couple of samples and say how
        # many were dropped instead.
        if len(obj) > 20:
            sample_budget = max(budget // 3, 100)
            parts = [_cap(_shrink_to_budget(item, sample_budget), sample_budget) for item in obj[:2]]
            parts.append(f"...[{len(obj) - 2} more item(s) omitted]")
        else:
            per_item = _share(budget, len(obj))
            parts = [_cap(_shrink_to_budget(item, per_item), per_item) for item in obj]
        return "[" + ", ".join(parts) + "]"

    if isinstance(obj, dict) and obj:
        per_item = _share(budget, len(obj))
        parts = [f'"{k}": {_cap(_shrink_to_budget(v, per_item), per_item)}' for k, v in obj.items()]
        return "{" + ", ".join(parts) + "}"

    return json.dumps(obj)


def _mcp_texts(raw) -> list:
    """An MCP result is a list of content blocks; a Zapier read has two -- the
    JSON payload and a trailing "Action run ID: ..." note. Returning their
    text (rather than str() of the whole list) gives the model real JSON
    instead of a Python repr with every quote backslash-escaped."""
    if isinstance(raw, list):
        return [block["text"] for block in raw if isinstance(block, dict) and block.get("text")]
    return [str(raw)]


def _sync_wrap_mcp_tool(mcp_tool):
    """MCP tools only implement an async call (confirmed directly: calling one
    synchronously raises "StructuredTool does not support sync invocation").
    This graph runs synchronously end to end -- app.stream()/.invoke(), the
    same contract the CLI and the Streamlit UI both depend on -- so each one
    needs a plain sync wrapper rather than pushing the whole graph to async
    for this one integration. asyncio.run() is safe here specifically because
    nothing in this graph is already running an event loop.

    The description and args schema come from ZAPIER_TOOL_CONTRACTS rather than
    from the server -- see the comment there for why."""
    args_schema, description = ZAPIER_TOOL_CONTRACTS[mcp_tool.name]

    def _run(**kwargs):
        # Every optional field arrives as None when the model didn't set it, and
        # these are all filters where "omitted" and "empty" mean different things
        # to Zapier -- an explicit empty filter is what produced a dead-end []
        # result once already. Drop them so the call is what the model meant.
        kwargs = {k: v for k, v in kwargs.items() if v is not None and v != ""}
        texts = _mcp_texts(asyncio.run(mcp_tool.ainvoke(kwargs)))
        text = "\n".join(texts)
        if len(text) <= MAX_MCP_RESULT_CHARS:
            return text

        shrunk = _shrink_to_budget(texts[0] if len(texts) == 1 else texts, MAX_MCP_RESULT_CHARS)
        return shrunk[:MAX_MCP_RESULT_CHARS] + (
            f"\n...[shrunk from {len(text)} characters -- large nested content was "
            "trimmed, but item counts and labels were kept where possible]"
        )

    return StructuredTool.from_function(
        func=_run,
        name=mcp_tool.name,
        description=description,
        args_schema=args_schema,
    )


def _load_zapier_tools() -> dict:
    client = MultiServerMCPClient(
        {"zapier": {"url": os.environ["ZAPIER_MCP_URL"], "transport": "streamable_http"}}
    )
    discovered = asyncio.run(client.get_tools())
    wrapped = [_sync_wrap_mcp_tool(t) for t in discovered if t.name in ZAPIER_TOOL_CONTRACTS]
    return {t.name: t for t in wrapped}


_zapier_tools = _load_zapier_tools()
ZAPIER_INSPECT = _zapier_tools["inspect_zapier_actions"]
ZAPIER_READ = _zapier_tools["execute_zapier_read_action"]
ZAPIER_WRITE = _zapier_tools["execute_zapier_write_action"]

RESEARCH_TOOLS = [read_section, ZAPIER_INSPECT, ZAPIER_READ]
WRITE_TOOLS = [update_section, ZAPIER_INSPECT, ZAPIER_WRITE]

# Any tool that can change something outside this process -- the local file or
# the user's real Google account -- goes through the same human-approval gate.
APPROVAL_REQUIRED_TOOLS = {"update_section", "execute_zapier_write_action"}

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

# Gemini on Vertex AI, authenticated by the service account that
# GOOGLE_APPLICATION_CREDENTIALS points to. Groq's free tier capped every
# model at 8,000 input tokens per minute, which one Zapier-heavy turn blew
# through on its own; Vertex's limits and Gemini's context window are orders of
# magnitude larger. Swap models by setting GEMINI_MODEL -- any Gemini model ID
# your project can call works.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")


def _gemini() -> ChatGoogleGenerativeAI:
    # No temperature=0 here, unlike the Groq exercises: Google recommends
    # keeping Gemini 3+ models at their default temperature, and lowering it
    # can make them loop on repetitive output.
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        vertexai=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )


# ---------------------------------------------------------------------------
# Specialists: each one is a self-contained subgraph with private state
# ---------------------------------------------------------------------------

# Steps one delegation may take inside a specialist. Each tool round costs 3
# (agent -> approval -> execute), and a cold Google Docs lookup is about 6
# tool calls (3 inspects to discover, then find-a-document, inspect, read).
SPECIALIST_STEP_LIMIT = 40

ZAPIER_GUIDANCE = (
    "Connected apps (via Zapier): resolve an action before you run it -- "
    "inspect_zapier_actions with no arguments, then with selected_api, then with "
    "tool_name for the exact parameter schema. Leave optional params out unless "
    "your task gives you a value for one. An inspect result describes the tools; it "
    "is never the user's content."
)

# Without this, a specialist that already had the answer kept "being
# thorough": after finding a doc's 6 tabs, the researcher went on to read all
# three notes.md sections nobody asked about -- ~1 minute of wasted calls.
STAY_ON_TASK = (
    "Do only what your task asks, and stop as soon as you have what it needs -- "
    "don't read or check anything the task didn't mention."
)

RESEARCHER_PROMPT = (
    "You are the research specialist on a small team. You can only READ: notes.md "
    "sections (read_section; sections are TODO, Ideas, Log) and the user's connected "
    "apps such as Google Docs.\n"
    f"{ZAPIER_GUIDANCE}\n"
    f"{STAY_ON_TASK}\n"
    "You work alone on one task, and whoever gave it to you never sees your tool "
    "calls -- only your final message. So finish with a short report of exactly what "
    "you found: quote notes.md section content verbatim, give real values from "
    "documents (names, counts, text), and include identifiers like a document's id "
    "so a later step can act on it. Never use placeholders. If you couldn't complete "
    "the task, say exactly what was missing instead of guessing."
)

WRITER_PROMPT = (
    "You are the writing specialist on a small team. You can only WRITE: replace a "
    "notes.md section (update_section -- it replaces the WHOLE section with exactly "
    "what you pass), or change the user's connected apps such as Google Docs.\n"
    f"{ZAPIER_GUIDANCE}\n"
    f"{STAY_ON_TASK}\n"
    "Write exactly the content your task specifies -- never improvise or pad it. "
    "Every write is shown to the user for approval first. If a write comes back "
    "rejected, do not retry it: report the rejection and the user's feedback.\n"
    "Whoever gave you the task never sees your tool calls -- only your final "
    "message. So finish with a short report of exactly what you changed, or exactly "
    "why you couldn't."
)


class SpecialistState(TypedDict):
    messages: Annotated[list, add_messages]
    # Approval decisions for the tool calls currently awaiting execution, keyed
    # by tool_call id. Set by `approval`, consumed and cleared by `execute`.
    decisions: dict


def _call_key(call: dict) -> tuple:
    return call["name"], json.dumps(call["args"], sort_keys=True)


def build_specialist(name: str, prompt: str, tools: list):
    model = _gemini().bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def agent(state: SpecialistState) -> dict:
        response = model.invoke([SystemMessage(prompt)] + state["messages"])
        response.name = name
        return {"messages": [response]}

    def route_after_agent(state: SpecialistState) -> str:
        return "approval" if state["messages"][-1].tool_calls else END

    def approval(state: SpecialistState) -> dict:
        # Interrupts only, no side effects: on resume LangGraph re-runs this
        # node from the top, and each interrupt() replays its stored answer.
        # Executing tools here would re-run the ones before the pause.
        decisions = {}
        for call in state["messages"][-1].tool_calls:
            if call["name"] in APPROVAL_REQUIRED_TOOLS:
                decisions[call["id"]] = interrupt({"tool": call["name"], "args": call["args"]})
        return {"decisions": decisions}

    def execute(state: SpecialistState) -> dict:
        *earlier, last = state["messages"]
        already_made = {_call_key(c) for m in earlier for c in (getattr(m, "tool_calls", None) or [])}
        results = []
        for call in last.tool_calls:
            decision = state["decisions"].get(call["id"])
            if _call_key(call) in already_made:
                # The classic stuck-loop failure: same call, same args, hoping
                # for a different answer. Answer it (an unanswered tool call is
                # an invalid history) without running it again.
                content = (
                    "[duplicate] You already made this exact call in this task and its "
                    "result is above -- it won't change. Use it, or stop and report."
                )
            elif decision is not None and not decision.get("approved"):
                feedback = decision.get("feedback") or "No reason given."
                content = f"[Rejected by user] {feedback} This change was NOT made."
            else:
                try:
                    content = tools_by_name[call["name"]].invoke(call["args"])
                except Exception as e:
                    # A failed call (bad params, a Zapier-side error) is
                    # information the model can act on -- e.g. it learns which
                    # param was missing -- not a reason to crash the turn.
                    content = f"[error] {type(e).__name__}: {e}"
            results.append(ToolMessage(content=str(content), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results, "decisions": {}}

    graph = StateGraph(SpecialistState)
    graph.add_node("agent", agent)
    graph.add_node("approval", approval)
    graph.add_node("execute", execute)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"approval": "approval", END: END})
    graph.add_edge("approval", "execute")
    graph.add_edge("execute", "agent")
    # No checkpointer of its own: invoked from inside a parent node, it uses the
    # parent's -- fresh private state per delegation, but interrupts (approval)
    # still pause and resume correctly.
    return graph.compile()


researcher_graph = build_specialist("researcher", RESEARCHER_PROMPT, RESEARCH_TOOLS)
writer_graph = build_specialist("writer", WRITER_PROMPT, WRITE_TOOLS)

# ---------------------------------------------------------------------------
# Supervisor: the parent graph
# ---------------------------------------------------------------------------


@tool
def route_to_researcher(instructions: str) -> str:
    """Delegate a READ task: notes.md sections, or the user's connected apps such
    as Google Docs. 'instructions' must be self-contained."""
    return ""


@tool
def route_to_writer(instructions: str) -> str:
    """Delegate a WRITE task: replace a notes.md section, or change the user's
    connected apps such as Google Docs. 'instructions' must be self-contained and
    give the exact content to write."""
    return ""


# The route_to_* tools are never executed: the supervisor node reads which one
# the model picked and runs that specialist. The specialist's report then
# becomes the ToolMessage answering that call, so the shared history stays a
# well-formed call -> result pair, exactly like any other tool.
SUPERVISOR_PROMPT = (
    "You coordinate two specialists to handle the user's requests about their notes "
    "file (notes.md, with ## sections TODO, Ideas, Log) and their connected apps such "
    "as Google Docs.\n"
    "- route_to_researcher: reads notes.md sections and documents.\n"
    "- route_to_writer: changes notes.md sections and documents. The user approves "
    "every write.\n\n"
    "Rules:\n"
    "- Each specialist starts with no memory of this conversation and sees only your "
    "instructions. Make them self-contained: name the exact notes.md section or the "
    "document (its title, or its id from an earlier report) and say exactly what to "
    "find or write.\n"
    "- update_section replaces a whole section. To add, remove or change part of one, "
    "have the researcher read it first, then give the writer the complete new content: "
    "the existing content verbatim plus your change.\n"
    "- Never answer a question about what's in notes.md or a document from memory or "
    "assumption. Use only facts from specialists' reports, and get a fresh report if "
    "anything was written since the last one.\n"
    "- Delegate one task at a time.\n"
    "- When the request is handled, or you need to ask the user something, reply to "
    "the user directly in plain text without calling a tool -- that ends the turn. "
    "Keep it short."
)

supervisor_model = _gemini().bind_tools([route_to_researcher, route_to_writer])

SPECIALIST_FOR_TOOL = {"route_to_researcher": "researcher", "route_to_writer": "writer"}


class State(TypedDict):
    messages: Annotated[list, add_messages]


def supervisor(state: State) -> dict:
    response = supervisor_model.invoke([SystemMessage(SUPERVISOR_PROMPT)] + state["messages"])
    response.name = "supervisor"
    return {"messages": [response]}


def route_after_supervisor(state: State) -> str:
    calls = state["messages"][-1].tool_calls
    return SPECIALIST_FOR_TOOL[calls[0]["name"]] if calls else END


def _delegate(name: str, specialist_graph):
    def node(state: State) -> dict:
        first, *extra = state["messages"][-1].tool_calls
        try:
            result = specialist_graph.invoke(
                {"messages": [HumanMessage(first["args"]["instructions"])], "decisions": {}},
                {"recursion_limit": SPECIALIST_STEP_LIMIT},
            )
            report = result["messages"][-1].text
        except GraphRecursionError:
            report = (
                f"The {name} couldn't finish within {SPECIALIST_STEP_LIMIT} steps. Tell the "
                "user it got stuck, or try again with more specific instructions."
            )
        replies = [ToolMessage(content=report or "(no report)", tool_call_id=first["id"], name=name)]
        # Only the first delegation runs; any extra parallel call still needs an
        # answer, or the next model call sees an unanswered tool call.
        replies += [
            ToolMessage(
                content="Not started -- delegate one task at a time.",
                tool_call_id=call["id"],
                name=SPECIALIST_FOR_TOOL.get(call["name"], call["name"]),
            )
            for call in extra
        ]
        return {"messages": replies}

    return node


graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", _delegate("researcher", researcher_graph))
graph.add_node("writer", _delegate("writer", writer_graph))
graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor", route_after_supervisor, {"researcher": "researcher", "writer": "writer", END: END}
)
graph.add_edge("researcher", "supervisor")
graph.add_edge("writer", "supervisor")


def build_app(checkpointer):
    return graph.compile(checkpointer=checkpointer)


def main(checkpointer):
    print("Multi-Agent Section Updater (supervisor + researcher + writer). Type 'quit' to exit.\n")

    app = build_app(checkpointer)

    thread_id = input("Thread id (reuse the same id to continue a conversation): ").strip() or "default"
    config = {"configurable": {"thread_id": thread_id}}

    existing = app.get_state(config)
    if existing.values.get("messages"):
        print(f"[resuming thread '{thread_id}', {len(existing.values['messages'])} messages already stored]\n")
    else:
        print(f"[starting new thread '{thread_id}']\n")

    if existing.next:
        interrupts = [i for task in existing.tasks for i in task.interrupts]
        if interrupts:
            print(f"[thread '{thread_id}' was paused awaiting approval -- resuming it now]")
            decision = ask_approval(interrupts[0].value)
            result = run_graph(app, Command(resume=decision), config)
        else:
            # next is set but there's no interrupt -- the previous run crashed
            # mid-step (e.g. a network error) before this node finished, not a
            # paused approval. Resuming with no new input retries that step.
            print(f"[thread '{thread_id}' didn't finish its last step last time -- retrying it now]")
            result = run_graph(app, None, config)
        print_trace(result)

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break

        result = run_graph(app, {"messages": [HumanMessage(user_input)]}, config)
        print_trace(result)


if __name__ == "__main__":
    # Windows consoles default to a legacy codepage (e.g. cp1252) that can't
    # encode a lot of characters LLMs commonly produce (checkmarks, em dashes,
    # curly quotes) -- printing one would crash with UnicodeEncodeError. UTF-8
    # covers all of them.
    sys.stdout.reconfigure(encoding="utf-8")
    with SqliteSaver.from_conn_string("checkpoints_multi.sqlite") as checkpointer:
        main(checkpointer)
