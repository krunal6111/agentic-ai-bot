"""
Exercise 7: Streamlit UI.

Wraps the multi-agent graph (multi_agent_section_updater.py) in a real chat
UI instead of a terminal loop -- the first thing in this whole project you
could actually show someone instead of a console transcript.

The one new concept Streamlit itself forces on you: it reruns this ENTIRE
script top-to-bottom on every interaction (a message sent, a button
clicked). There's no `while True: input()` loop here at all -- state that
must survive a rerun goes in st.session_state, and the thread's real
conversation history lives in LangGraph's own checkpointer, not a parallel
list we'd have to keep in sync ourselves. Every rerun just asks the
checkpointer "what's the state of this thread right now?" and renders
whatever comes back -- including mid-turn, if the previous rerun stopped at
an approval interrupt.

The "which agent is doing what" live display (the user's actual request)
drives directly off app.stream(..., stream_mode="updates"): each node's
update becomes a step in a chat-style step timeline (st.status(type="step")),
the same pattern Claude/ChatGPT use for tool-call timelines.
"""

import logging
import sqlite3
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from multi_agent_section_updater import build_app
from section_updater import CONNECTION_RETRIES, CONNECTION_RETRY_DELAY_SECONDS, NOTES_PATH, RECURSION_LIMIT

load_dotenv(override=True)

st.set_page_config(page_title="Notes agent", page_icon=":material/edit_note:")

# ---------------------------------------------------------------------------
# Shared resources: built once per server process (not per session, not per
# rerun) via st.cache_resource, same as caching a DB connection or API client.
# check_same_thread=False because Streamlit may service different sessions'
# reruns on different threads.
# ---------------------------------------------------------------------------


@st.cache_resource
def get_app():
    conn = sqlite3.connect("checkpoints_streamlit.sqlite", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return build_app(checkpointer)


app = get_app()

# ---------------------------------------------------------------------------
# File logging: a plain-text trace of what actually happened underneath --
# every node's raw messages, not just the curated step timeline the UI
# shows. Streamlit's own terminal doesn't print any of this on its own
# (unlike the CLI exercises' print_trace), so without this there's no way to
# see what a turn actually did short of reading the checkpointer's raw
# state. Cached like get_app() so the handler is attached once per process,
# not re-added on every rerun.
# ---------------------------------------------------------------------------

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)


@st.cache_resource
def get_logger():
    logger = logging.getLogger("notes_agent")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(LOG_DIR / "streamlit_app.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    return logger


logger = get_logger()


def log_message(thread_id, m):
    tag = f"{m.type}:{getattr(m, 'name', None)}" if getattr(m, "name", None) else m.type
    tool_calls = getattr(m, "tool_calls", None)
    suffix = f" tool_calls={tool_calls}" if tool_calls else ""
    logger.info(f"[{thread_id}] [{tag}] {str(m.content)!r}{suffix}")


# ---------------------------------------------------------------------------
# Turning the persisted message list into something renderable. There's no
# separate "steps" bookkeeping anywhere -- a turn's steps are just its
# intermediate messages, reclassified on the fly, whether we're replaying
# finished history or catching up mid-stream after an approval pause.
# ---------------------------------------------------------------------------

STEP_LABELS = {
    "read_section": ("Read the section", ":material/visibility:"),
    "update_section": ("Updated the section", ":material/edit_note:"),
    "inspect_zapier_actions": ("Looked up action details", ":material/travel_explore:"),
    "execute_zapier_read_action": ("Read from a connected app", ":material/visibility:"),
    "execute_zapier_write_action": ("Wrote to a connected app", ":material/edit_note:"),
}


def describe_event(message):
    """(label, icon, detail) for a message worth showing as a step in the
    timeline, or None if it shouldn't appear at all (e.g. a specialist's bare
    tool-call proposal, which is a decision, not a result)."""
    if message.type == "tool":
        tool_name = getattr(message, "name", None) or "tool"
        label, icon = STEP_LABELS.get(tool_name, (f"Called {tool_name}", ":material/bolt:"))
        return label, icon, str(message.content)
    if message.type == "human":
        content = str(message.content)
        if content.startswith("[Edit rejected by user]"):
            return "Edit rejected -- revising", ":material/undo:", content
        if content.startswith("[system note]"):
            return "Caught a mistake -- reconsidering", ":material/warning:", content
        return None  # a real user message, not a step
    return None  # an AIMessage proposing a tool call, or anything else


def is_new_user_turn(message) -> bool:
    return message.type == "human" and describe_event(message) is None


def build_turns(messages):
    """Group the full persisted message list into real user turns:
    {"user": str, "events": [(label, icon, detail), ...], "reply": str | None}.
    reply is None for a turn still in progress (e.g. paused on approval)."""
    turns = []
    current = None
    for m in messages:
        if is_new_user_turn(m):
            if current is not None:
                turns.append(current)
            current = {"user": m.content, "events": [], "reply": None}
            continue
        if current is None:
            continue
        if m.type == "ai" and getattr(m, "name", None) == "supervisor":
            current["reply"] = m.content
            continue
        event = describe_event(m)
        if event is not None:
            current["events"].append(event)
    if current is not None:
        turns.append(current)
    return turns


def render_steps(events, live=False):
    """live=True uses st.status (a currently-running turn); live=False uses
    st.expander (static replay of finished history) -- same visual family,
    chat-ui.md's own distinction between the two."""
    if not events:
        return
    container = st.status(f"Worked through {len(events)} step(s)", type="compact") if live else st.expander(
        f"Worked through {len(events)} step(s)", icon=":material/history:"
    )
    with container:
        for label, icon, detail in events:
            with st.status(label, type="step", state="complete"):
                if detail:
                    st.caption(detail)
    if live:
        container.update(label=f"Worked through {len(events)} step(s)", state="complete")


# ---------------------------------------------------------------------------
# Driving the graph. A small generator with its own connection-retry handling
# (mirrors section_updater.py's run_graph, but kept separate rather than
# reused -- that function is console-print-based and already battle-tested by
# the CLI exercises; duplicating ~10 lines here is lower-risk than reshaping
# it to also serve a live UI).
# ---------------------------------------------------------------------------


def stream_turn(update, run_config):
    """Yields each {node_name: state_update} chunk as the graph runs, retrying
    a transient connection failure. Returns normally on a clean finish or on
    hitting an interrupt -- callers tell the difference via app.get_state()."""
    for attempt in range(CONNECTION_RETRIES + 1):
        try:
            for chunk in app.stream(update, config=run_config, stream_mode="updates"):
                yield chunk
                if "__interrupt__" in chunk:
                    return
            return
        except APIConnectionError:
            if attempt == CONNECTION_RETRIES:
                raise
            st.toast(f"Connection to Groq failed -- retrying ({attempt + 1}/{CONNECTION_RETRIES})...")
            time.sleep(CONNECTION_RETRY_DELAY_SECONDS)


def run_live_turn(update, run_config):
    """Streams one turn with a live step timeline, then reruns the app so the
    final render goes through the normal history path (build_turns) instead
    of staying in this one-off live branch."""
    thread_id = run_config["configurable"]["thread_id"]
    if isinstance(update, dict):
        for m in update.get("messages", []):
            log_message(thread_id, m)
    else:
        logger.info(f"[{thread_id}] [resume] {update.resume!r}")

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        status = st.status(":shimmer[Working]", type="compact")
        step_count = 0
        try:
            with status:
                for chunk in stream_turn(update, run_config):
                    if "__interrupt__" in chunk:
                        logger.info(f"[{thread_id}] [interrupt] {chunk['__interrupt__'][0].value!r}")
                        status.update(label="Waiting for your approval below", state="running")
                        st.rerun()
                    for node_update in chunk.values():
                        if not isinstance(node_update, dict):
                            continue
                        for m in node_update.get("messages", []):
                            log_message(thread_id, m)
                            event = describe_event(m)
                            if event is None:
                                continue
                            label, icon, detail = event
                            with st.status(label, type="step", state="complete"):
                                if detail:
                                    st.caption(detail)
                            step_count += 1
            status.update(label=f"Worked through {step_count} step(s)", state="complete")
        except GraphRecursionError:
            logger.info(f"[{thread_id}] [error] recursion limit hit")
            status.update(label="Got stuck looping", state="error")
            st.error(f"Didn't converge within {RECURSION_LIMIT} steps -- try rephrasing your request.")
            return
        except APIConnectionError:
            logger.info(f"[{thread_id}] [error] connection failed")
            status.update(label="Connection failed", state="error")
            st.error("Could not reach Groq after retrying. Your progress is saved -- just try again.")
            return
    st.rerun()


# ---------------------------------------------------------------------------
# Session setup: just the thread id. Everything else is derived fresh from
# the checkpointer every rerun.
# ---------------------------------------------------------------------------

st.session_state.setdefault("thread_id", f"streamlit-{int(time.time())}")

with st.sidebar:
    st.subheader("Thread")
    st.caption(st.session_state.thread_id)
    if st.button("New conversation", icon=":material/add:"):
        st.session_state.thread_id = f"streamlit-{int(time.time())}"
        st.rerun()

    st.subheader("notes.md")
    with open(NOTES_PATH, encoding="utf-8") as f:
        st.code(f.read(), language="markdown")

st.title("Notes agent")
st.caption("Supervisor + researcher + writer, same graph as multi_agent_section_updater.py")

config = {"configurable": {"thread_id": st.session_state.thread_id}}
run_config = {**config, "recursion_limit": RECURSION_LIMIT}

existing = app.get_state(config)
messages = existing.values.get("messages", [])
turns = build_turns(messages)

for turn in turns:
    with st.chat_message("user"):
        st.write(turn["user"])
    if turn["events"] or turn["reply"] is not None:
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            render_steps(turn["events"], live=False)
            if turn["reply"] is not None:
                st.write(turn["reply"])

# A pending approval interrupt takes over the input area instead of chat_input.
pending_task = existing.tasks[0] if existing.next and existing.tasks else None
pending_interrupt = pending_task.interrupts[0].value if pending_task and pending_task.interrupts else None

if pending_interrupt is not None:
    with st.form("approval_form", border=True):
        st.write(f"**Proposed edit** -- `{pending_interrupt['tool']}`")
        st.code(str(pending_interrupt["args"]))
        feedback = st.text_input("Feedback if rejecting (optional)")
        col1, col2 = st.columns(2)
        approve = col1.form_submit_button("Approve", type="primary", icon=":material/check:")
        reject = col2.form_submit_button("Reject", icon=":material/close:")
    if approve or reject:
        decision = {"approved": True} if approve else {"approved": False, "feedback": feedback}
        run_live_turn(Command(resume=decision), run_config)
else:
    prompt = st.chat_input("Ask about notes.md, or ask for an edit")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        run_live_turn({"messages": [HumanMessage(prompt)]}, run_config)
