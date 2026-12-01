"""
Exercise 5: Multi-Agent Supervisor.

Same notes.md, same two tools (update_section, read_section) as
section_updater.py -- but instead of one agent doing everything, three
specialist roles hand off through a central supervisor:

  - supervisor: routes only. Decides who acts next (researcher / writer / end)
    and hands them a scoped instruction. Never touches a tool itself.
  - researcher: can only call read_section.
  - writer: can only call update_section (still gated by human approval).

Every specialist routes back to the supervisor after its tool runs -- a
hub-and-spoke shape, as opposed to section_updater.py's single agent that
always looped back to itself. Diff the two files to see exactly what changed
to go from one agent to three.

Extension: besides notes.md, researcher and writer can also read/write the
user's Google Docs over a Zapier-hosted MCP server (streamable HTTP, not the
local stdio server from Exercise 6). Zapier exposes one FIXED meta-tool set
for every connected app rather than a tool per action, and those tools are
async-only -- see _sync_wrap_mcp_tool below for why and how that's bridged
into this otherwise fully synchronous graph.
"""

import asyncio
import json
import os
import sys
from typing import Annotated, Optional

from typing_extensions import TypedDict
from dotenv import load_dotenv
from groq import BadRequestError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool, tool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from section_updater import ask_approval, print_trace, read_section, run_graph, update_section

load_dotenv(override=True)

# Zapier's MCP server exposes one FIXED meta-tool set for every connected app,
# not a tool per action: the model must call inspect_zapier_actions to resolve
# an enabled action's exact schema, then execute_zapier_read_action /
# execute_zapier_write_action with that resolved schema. We only bind those
# three -- the server also offers account-management tools (enable/disable
# actions, manage connections, create/delete skills) that have no business
# being handed to a notes-editing agent.
ZAPIER_TOOL_NAMES = {"inspect_zapier_actions", "execute_zapier_read_action", "execute_zapier_write_action"}


#  A real Zapier result can be enormous -- "get_document_tabs_content" on one
# ordinary-sized doc came back as 2.8 MILLION characters (Google's tabs
# export includes full formatting metadata, not just text), and worse: a
# blind character cut landed entirely inside tab #1's content, so the model
# never saw that 5 more tabs existed and confidently reported "just one tab"
# -- a wrong answer that looks right. There's no way to ask Zapier for just a
# summary, so the fix has to happen on our side, after the fact.
MAX_MCP_RESULT_CHARS = 120000


def _cap(text: str, budget: int) -> str:
    return text if len(text) <= budget else text[:budget] + "...[cut]"


def _shrink_to_budget(obj, budget: int) -> str:
    """Recursively re-serializes obj to a STRING hard-capped at roughly
    `budget` characters at every level (not just leaves -- a child's own
    nested structure or repeated JSON-escaping can otherwise blow past the
    share it was given, which is exactly what let an earlier version of
    this still come out ten times over budget). Favors BREADTH over depth:
    a list's or dict's budget is split evenly across its children, so a
    many-item list (e.g. 6 tabs) keeps every item's short identifying
    fields (title, index, id) rather than one item's deep nested body
    crowding the rest out -- which is exactly what a flat character cut
    did. A string that looks like embedded JSON (Zapier nests a
    JSON-encoded string inside its own JSON envelope) is parsed and shrunk
    too, instead of being treated as one opaque blob."""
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
        # structure we actually care about -- split the budget evenly so
        # every item survives. A LONG list (e.g. hundreds of paragraph
        # elements inside one tab's body) is the opposite: splitting evenly
        # would give each item a tiny-but-nonzero floor that adds up right
        # back to the original size. Past a couple dozen items, keep just a
        # couple of samples and say how many were dropped instead.
        if len(obj) > 20:
            sample_budget = max(budget // 3, 100)
            parts = [_cap(_shrink_to_budget(item, sample_budget), sample_budget) for item in obj[:2]]
            parts.append(f"...[{len(obj) - 2} more item(s) omitted]")
        else:
            per_item = max(budget // len(obj), 80)
            parts = [_cap(_shrink_to_budget(item, per_item), per_item) for item in obj]
        return "[" + ", ".join(parts) + "]"

    if isinstance(obj, dict) and obj:
        per_item = max(budget // len(obj), 80)
        parts = [f'"{k}": {_cap(_shrink_to_budget(v, per_item), per_item)}' for k, v in obj.items()]
        return "{" + ", ".join(parts) + "}"

    return json.dumps(obj)


def _sync_wrap_mcp_tool(mcp_tool):
    """MCP tools only implement an async call (confirmed directly: calling one
    synchronously raises "StructuredTool does not support sync invocation").
    This graph runs synchronously end to end -- app.stream()/.invoke(), the
    same contract the CLI and the Streamlit UI both depend on -- so each one
    needs a plain sync wrapper rather than pushing the whole graph to async
    for this one integration. asyncio.run() is safe here specifically because
    nothing in this graph is already running an event loop."""
    def _run(**kwargs):
        raw = asyncio.run(mcp_tool.ainvoke(kwargs))
        text = str(raw)
        if len(text) <= MAX_MCP_RESULT_CHARS:
            return text

        shrunk_text = _shrink_to_budget(raw, MAX_MCP_RESULT_CHARS)
        if len(shrunk_text) > MAX_MCP_RESULT_CHARS:
            # _shrink_to_budget hard-caps at every level, so this shouldn't
            # trigger in practice -- a backstop in case some combination of
            # separators/brackets adds up across an unusually wide structure.
            shrunk_text = shrunk_text[:MAX_MCP_RESULT_CHARS]
        return shrunk_text + (
            f"\n...[shrunk from {len(text)} characters -- large nested content was "
            "trimmed, but item counts and labels were kept where possible]"
        )

    return StructuredTool.from_function(
        func=_run,
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=mcp_tool.args_schema,
    )


def _load_zapier_tools() -> dict:
    client = MultiServerMCPClient(
        {"zapier": {"url": os.environ["ZAPIER_MCP_URL"], "transport": "streamable_http"}}
    )
    discovered = asyncio.run(client.get_tools())
    wrapped = [_sync_wrap_mcp_tool(t) for t in discovered if t.name in ZAPIER_TOOL_NAMES]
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


class State(TypedDict):
    messages: Annotated[list, add_messages]
    approved: bool
    instructions: Optional[str]
    next_specialist: Optional[str]
    last_tool_call: Optional[dict]


# The supervisor routes by calling one of these "handoff" tools. They're never
# executed -- the supervisor node reads which one the model picked and turns that
# into a routing decision. We use handoff tools instead of structured output
# (a Pydantic schema) because openai/gpt-oss-20b is trained to express routing as
# literal tool calls; forcing a JSON schema made it emit a malformed tool call
# every time and hard-error (400). Given real tools, it routes deterministically.
@tool
def route_to_researcher(instructions: str) -> str:
    """Delegate to the researcher, who can only READ a section. 'instructions'
    must name the exact section to read."""
    return ""


@tool
def route_to_writer(instructions: str) -> str:
    """Delegate to the writer, who REPLACES a section's entire content.
    'instructions' must give the section name and the EXACT full new content the
    section should end up with (existing items plus the change, minus removals)."""
    return ""


@tool
def finish() -> str:
    """End the turn and reply to the user. Call this when the request is fully
    handled, it's a question already answerable from the conversation, or you need
    to stop and ask the user something. Takes NO arguments -- the reply to the user
    is written separately."""
    return ""


SUPERVISOR_TOOLS = [route_to_researcher, route_to_writer, finish]

# The specialists (researcher/writer) run on gpt-oss-20b: it's reliable at calling
# an action tool (read_section / update_section) with simple args. The SUPERVISOR
# runs on the larger qwen3.8-27b, because routing needs stronger judgement --
# gpt-oss-20b kept re-routing to the writer after a write already succeeded (an
# infinite loop), while qwen correctly recognizes the finished state and calls
# finish. reply_model is toolless: we never ask a model to emit prose inside a tool
# call (gpt-oss produced malformed JSON doing that), so the user-facing reply is a
# plain, separate completion instead.
base_model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
reply_model = base_model
researcher_model = base_model.bind_tools(RESEARCH_TOOLS)
writer_model = base_model.bind_tools(WRITE_TOOLS)

# tool_choice="required" forces the supervisor to commit to one handoff tool each
# turn. The occasional "required but didn't call a tool" 400 is non-deterministic,
# so the retry loop in supervisor() clears it (we saw up to 2 in a row, so allow 3).
supervisor_model = ChatGroq(model="qwen/qwen3.8-27b", temperature=0).bind_tools(
    SUPERVISOR_TOOLS, tool_choice="required"
)

SUPERVISOR_RETRIES = 3
REPLY_RETRIES = 2

FINAL_REPLY_PROMPT = (
    "You are replying to the user on behalf of an assistant that edits a notes "
    "file (## sections: TODO, Ideas, Log) and can also read/write the user's "
    "Google Docs via a connected Zapier integration. Based only on the "
    "conversation so far, reply in one or two short sentences: confirm what "
    "was just changed, or answer the user's question using content that was "
    "read or looked up earlier. Do not call tools, and do not invent sections "
    "or content you haven't seen -- but don't deny a capability the "
    "conversation already shows you have, either."
)


SUPERVISOR_PROMPT = (
    "You are the supervisor of a two-person team that can edit a markdown "
    "notes file (## sections: TODO, Ideas, Log) AND read/write the user's "
    "Google Docs (via a connected Zapier integration). You never touch either "
    "yourself -- you decide who acts next by calling exactly one handoff tool.\n\n"
    "- route_to_researcher: the researcher can ONLY read -- a notes.md "
    "section, or a Google Doc.\n"
    "- route_to_writer: the writer can ONLY write -- replace a notes.md "
    "section's entire content, or write/append to a Google Doc. It cannot add "
    "or remove a single line of a notes.md section on its own, so for that "
    "case your instructions must spell out the EXACT full final content the "
    "section should end up with.\n"
    "- finish: end the turn and reply to the user.\n\n"
    "Rules:\n"
    "- You do not know what's currently in notes.md, in any Google Doc, or "
    "which Zapier actions are enabled, until the researcher has actually "
    "checked in THIS conversation. Never answer a question about current "
    "state from assumption or general knowledge -- route to route_to_researcher "
    "first, every time, even for a simple-sounding 'what's enabled' / 'what "
    "does X say' question.\n"
    "- Say explicitly in your instructions whether the target is a notes.md "
    "section or a Google Doc -- the specialist needs to know which tool to "
    "use.\n"
    "- Only a read result (a plain string you can quote verbatim) counts as "
    "knowing a section's or document's CURRENT content. If that target was "
    "written to any time after that read, the read is stale -- treat it as if "
    "you never read it.\n"
    "- If the user wants to add, remove, or otherwise partially change a "
    "section or document, and you do not hold a non-stale read for that exact "
    "target, call route_to_researcher first, naming the exact target to read. "
    "When in doubt, re-read -- one extra read is cheap, a stale guess is not.\n"
    "- Once you hold a non-stale read, or the user already gave you the exact "
    "full content, call route_to_writer with instructions giving the target "
    "and the EXACT full new content (existing content plus the change, minus "
    "anything removed).\n"
    "- An inspect_zapier_actions result is a read-only lookup of which actions "
    "exist and their parameter schemas -- it is metadata about the tools "
    "themselves, NEVER the user's actual document content, and it NEVER means "
    "a document was read or written. Whenever the user wants real content "
    "(document names, text, values) or wants something changed, and the most "
    "recent result is only an inspect_zapier_actions result -- not yet an "
    "execute_zapier_read_action or execute_zapier_write_action result -- that "
    "goal is NOT accomplished yet. Route to the same specialist again so it "
    "can make the actual execute_zapier_* call with the schema it just "
    "learned. Never answer with a placeholder like '(list pending)' or "
    "similar -- either get the real data via execute_zapier_read_action, or "
    "tell the user you couldn't retrieve it.\n"
    "- If the request is a plain question you can already answer, or there is "
    "nothing left to do (e.g. an execute_zapier_write_action or update_section "
    "result confirms the edit already happened), call finish.\n"
    "- If the writer's edit was just rejected by the user (look for an "
    "'[Edit rejected by user]' message), take their feedback into account and act "
    "again -- route_to_writer with revised instructions, route_to_researcher if "
    "you need more information, or finish if you should ask the user something.\n"
    "- If a specialist's last message is plain text (no tool call) saying it's "
    "missing required information, do not re-route hoping for a different "
    "outcome -- call finish and either explain the limitation or ask the user "
    "for exactly what's missing (e.g. the document's exact name or ID)."
)

RESEARCHER_PROMPT = (
    "You are the research specialist. You can only read, never write.\n"
    "- notes.md section: call read_section with the section name.\n"
    "- Google Doc (or anything else connected via Zapier): first call "
    "inspect_zapier_actions with no arguments to get the enabled action's "
    "exact action, selected_api, tool_name, and params schema. Then call "
    "execute_zapier_read_action with those exact resolved values, filled in "
    "with whatever specific document/target the supervisor's instructions "
    "describe, to actually read the content. Only resolve a REQUIRED param "
    "you don't have a value for (e.g. via a further inspect_zapier_actions "
    "call with enum_property set). Never drill into an OPTIONAL param's "
    "dynamic enum (e.g. a 'drive' or 'folder' dropdown) just to be thorough "
    "-- leave optional params out entirely unless the user specifically gave "
    "you a value for one. If a REQUIRED param's value isn't in the "
    "supervisor's instructions and you have no way to get it, stop and say "
    "so in plain text -- do not guess a value, and do not keep calling "
    "inspect_zapier_actions hoping an answer appears.\n"
    "Follow the supervisor's instructions exactly."
)

WRITER_PROMPT = (
    "You are the writing specialist. You can only write, never read.\n"
    "- notes.md section: call update_section with the exact section name and "
    "exact full new content given to you.\n"
    "- Google Doc (or anything else connected via Zapier): first call "
    "inspect_zapier_actions with no arguments to get the enabled action's "
    "exact action, selected_api, tool_name, and params schema. Then call "
    "execute_zapier_write_action with those exact resolved values, filled in "
    "with the exact content the supervisor's instructions describe, to "
    "actually make the change. Only resolve a REQUIRED param you don't have "
    "a value for (e.g. via a further inspect_zapier_actions call with "
    "enum_property set). Never drill into an OPTIONAL param's dynamic enum "
    "(e.g. a 'drive' or 'folder' dropdown) just to be thorough -- leave "
    "optional params out entirely unless the user specifically gave you a "
    "value for one. If a REQUIRED param's value isn't in the supervisor's "
    "instructions and you have no way to get it, stop and say so in plain "
    "text -- do not guess a value, and do not keep calling "
    "inspect_zapier_actions hoping an answer appears.\n"
    "Do not improvise content beyond what the instructions specify."
)


def _supervisor_fallback() -> State:
    return {
        "messages": [
            AIMessage(
                content=(
                    "Something went wrong while deciding what to do next. "
                    "Could you rephrase your request?"
                ),
                name="supervisor",
            )
        ],
        "next_specialist": "end",
        "instructions": None,
    }


def _final_reply(state: State) -> str:
    """reply_model is toolless, but openai/gpt-oss-20b is trained so heavily toward
    tool-calling that given a history dense with prior tool calls, it can still try
    to emit one even with no tools declared in the request -- Groq then 400s
    ("Tool choice is none, but model called a tool") instead of LangChain
    recovering client-side. Same non-deterministic failure class we saw in the
    supervisor's own handoff call, so: retry a couple of times, then fall back to
    a plain confirmation built from the last tool result rather than crash."""
    for _ in range(REPLY_RETRIES + 1):
        try:
            reply = reply_model.invoke([SystemMessage(FINAL_REPLY_PROMPT)] + state["messages"])
            if reply.content:
                return reply.content
        except BadRequestError:
            pass

    last = state["messages"][-1] if state["messages"] else None
    if last is not None and getattr(last, "type", None) == "tool":
        return f"Done -- {last.content}"
    return "Done."


def supervisor(state: State) -> State:
    messages = [SystemMessage(SUPERVISOR_PROMPT)] + state["messages"]

    # tool_choice="required" makes the model pick a handoff tool; the rare 400 or
    # empty-tool_calls reply is non-deterministic, so retry before giving up.
    response = None
    for attempt in range(SUPERVISOR_RETRIES + 1):
        try:
            response = supervisor_model.invoke(messages)
            if response.tool_calls:
                break
        except BadRequestError:
            pass
        if attempt == SUPERVISOR_RETRIES:
            return _supervisor_fallback()

    call = response.tool_calls[0]
    # NOTE: we never add `response` (the handoff tool-call message) to state --
    # it would be an AIMessage with an unanswered tool_call, which the next LLM
    # call would reject. The handoff is consumed here and turned into routing.
    if call["name"] == "finish":
        return {
            "messages": [AIMessage(content=_final_reply(state), name="supervisor")],
            "next_specialist": "end",
            "instructions": None,
        }

    target = "researcher" if call["name"] == "route_to_researcher" else "writer"
    return {"next_specialist": target, "instructions": call["args"].get("instructions")}


def route_after_supervisor(state: State) -> str:
    return state["next_specialist"]


def researcher(state: State) -> State:
    handoff = HumanMessage(f"Supervisor instructions: {state.get('instructions') or '(none given)'}")
    try:
        response = researcher_model.invoke([SystemMessage(RESEARCHER_PROMPT), handoff] + state["messages"])
    except BadRequestError:
        # The researcher is only bound to read_section -- if it tries to call
        # anything else, Groq rejects the tool call outright (400), not a
        # retryable network error. Bounce to the supervisor with a note instead
        # of crashing the whole run.
        return {
            "messages": [
                HumanMessage(
                    "[system note] The researcher couldn't act on those instructions. "
                    "Name the exact section to read and try again."
                )
            ]
        }
    response.name = "researcher"
    return {"messages": [response]}


def route_after_researcher(state: State) -> str:
    last_message = state["messages"][-1]
    return "check_repeat" if getattr(last_message, "tool_calls", None) else "supervisor"


def writer(state: State) -> State:
    handoff = HumanMessage(f"Supervisor instructions: {state.get('instructions') or '(none given)'}")
    try:
        response = writer_model.invoke([SystemMessage(WRITER_PROMPT), handoff] + state["messages"])
    except BadRequestError:
        # The writer is only bound to update_section -- if it tries to call
        # anything else (e.g. it doesn't trust its instructions and wants to
        # re-check by reading), Groq rejects the tool call outright (400), not a
        # retryable network error. Bounce to the supervisor with a note instead
        # of crashing the whole run, so it can route to the researcher for a
        # fresh read and retry the writer with better instructions.
        return {
            "messages": [
                HumanMessage(
                    "[system note] The writer couldn't act on those instructions -- "
                    "it needs the section's exact current content spelled out. Route "
                    "to the researcher for a fresh read, then retry the writer."
                )
            ]
        }
    response.name = "writer"
    return {"messages": [response]}


def route_after_writer(state: State) -> str:
    last_message = state["messages"][-1]
    return "check_repeat" if getattr(last_message, "tool_calls", None) else "supervisor"


def check_repeat(state: State):
    """Shared by both specialists (mirrors section_updater.py's own check_repeat):
    catch a tool being called with the exact same args as last time, back to
    back -- the classic stuck-loop failure mode. Without this, a repeat just
    keeps burning steps until RECURSION_LIMIT kills the whole run; with it, the
    supervisor gets a clear nudge to reconsider on its very next turn instead."""
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    current_call = {"name": tool_call["name"], "args": tool_call["args"]}

    if current_call == state.get("last_tool_call"):
        return {
            "last_tool_call": None,
            "messages": [
                HumanMessage(
                    "[system note] That exact tool call was just made and its result "
                    "is already above -- calling it again won't give new information. "
                    "Route to the supervisor to reconsider instead of repeating it."
                )
            ],
        }

    return {"last_tool_call": current_call}


def route_after_check(state: State) -> str:
    last_message = state["messages"][-1]
    if last_message.type == "human":
        # check_repeat injected a correction instead of letting the call through
        return "supervisor"
    tool_call = last_message.tool_calls[0]
    return "approval" if tool_call["name"] in APPROVAL_REQUIRED_TOOLS else "tools"


def approval(state: State) -> State:
    last_message = state["messages"][-1]
    tool_call = next(tc for tc in last_message.tool_calls if tc["name"] in APPROVAL_REQUIRED_TOOLS)

    decision = interrupt({"tool": tool_call["name"], "args": tool_call["args"]})

    if decision.get("approved"):
        return {"approved": True}

    feedback = decision.get("feedback") or "The user rejected this edit."
    return {
        "approved": False,
        "messages": [HumanMessage(f"[Edit rejected by user] {feedback}")],
    }


def route_after_approval(state: State) -> str:
    return "tools" if state.get("approved") else "supervisor"


graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("check_repeat", check_repeat)
graph.add_node("approval", approval)
graph.add_node("tools", ToolNode(RESEARCH_TOOLS + WRITE_TOOLS))

graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor", route_after_supervisor, {"researcher": "researcher", "writer": "writer", "end": END}
)
graph.add_conditional_edges(
    "researcher", route_after_researcher, {"check_repeat": "check_repeat", "supervisor": "supervisor"}
)
graph.add_conditional_edges(
    "writer", route_after_writer, {"check_repeat": "check_repeat", "supervisor": "supervisor"}
)
graph.add_conditional_edges(
    "check_repeat", route_after_check, {"approval": "approval", "tools": "tools", "supervisor": "supervisor"}
)
graph.add_conditional_edges("approval", route_after_approval, {"tools": "tools", "supervisor": "supervisor"})
graph.add_edge("tools", "supervisor")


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
        task = existing.tasks[0] if existing.tasks else None
        if task and task.interrupts:
            print(f"[thread '{thread_id}' was paused awaiting approval -- resuming it now]")
            decision = ask_approval(task.interrupts[0].value)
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

        # last_tool_call is reset here so check_repeat only guards within THIS
        # turn's tool-call loop, not against a legitimate repeat in a later turn.
        result = run_graph(app, {"messages": [HumanMessage(user_input)], "last_tool_call": None}, config)
        print_trace(result)


if __name__ == "__main__":
    # Windows consoles default to a legacy codepage (e.g. cp1252) that can't
    # encode a lot of characters LLMs commonly produce (checkmarks, em dashes,
    # curly quotes) -- printing one would crash with UnicodeEncodeError. UTF-8
    # covers all of them.
    sys.stdout.reconfigure(encoding="utf-8")
    with SqliteSaver.from_conn_string("checkpoints_multi.sqlite") as checkpointer:
        main(checkpointer)
