# LangGraph Analyst Team

A set of progressively more advanced LangGraph exercises built around one running example: an agent that edits a markdown notes file (`notes.md`) made of `## TODO`, `## Ideas`, and `## Log` sections. Each file adds one new LangGraph/MCP concept on top of the last while solving the same underlying task, so they're meant to be diffed against each other, not just run in isolation.

Models are served via [Groq](https://groq.com/) (`langchain-groq`).

## Exercises

| File | Exercise | What it adds |
|---|---|---|
| [section_updater.py](section_updater.py) | 1 | A minimal single-agent `StateGraph`: agent &rarr; tool &rarr; agent loop, with `read_section`/`update_section` as local `@tool` functions, a human-in-the-loop approval gate before any write, and a stuck-loop guard (`check_repeat`). |
| [notes_mcp_server.py](notes_mcp_server.py) + [mcp_section_updater.py](mcp_section_updater.py) | 6 | The same two tools, but served from a separate process over MCP (stdio transport) instead of local function calls — the client discovers tools at runtime rather than importing them. |
| [multi_agent_section_updater.py](multi_agent_section_updater.py) | 5 | A supervisor/researcher/writer hub-and-spoke graph: a supervisor routes to specialists instead of one agent doing everything, and the specialists can also read/write the user's Google Docs through a Zapier-hosted MCP server. |
| [streamlit_app.py](streamlit_app.py) | 7 | Wraps the multi-agent graph in a Streamlit chat UI, with a live step timeline, persisted conversation history (via LangGraph's SQLite checkpointer), and an approval form for gated edits. |

`section_updater.py` also exports a few shared helpers (`run_graph`, `print_trace`, `ask_approval`, the tools themselves) reused by the later exercises.

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set:

```
GROQ_API_KEY=your-groq-api-key
```

The multi-agent exercise ([multi_agent_section_updater.py](multi_agent_section_updater.py)) additionally needs a Zapier MCP server URL for the Google Docs integration:

```
ZAPIER_MCP_URL=your-zapier-mcp-server-url
```

## Running

```bash
# Exercise 1: single agent, local tools
python section_updater.py

# Exercise 6: single agent, tools served over MCP
python mcp_section_updater.py

# Exercise 5: supervisor + researcher + writer, plus Zapier/Google Docs
python multi_agent_section_updater.py

# Exercise 7: the multi-agent graph behind a Streamlit UI
streamlit run streamlit_app.py
```

The CLI exercises prompt for a thread id — reuse the same id to continue a conversation; conversation state is persisted to a local SQLite checkpoint file per exercise (`checkpoints.sqlite`, `checkpoints_multi.sqlite`, `checkpoints_streamlit.sqlite`).

Any edit to `notes.md` (via `update_section`) pauses for human approval before being applied.
