"""
Exercise 6: MCP Tool Client.

Re-does Exercises 1+2 (update_section + read_section on notes.md, one agent
node, a tool node, conditional routing between them) -- but the tools are no
longer local @tool functions. They're discovered from notes_mcp_server.py, a
separate process, over MCP. The graph SHAPE doesn't change at all from
Exercise 2; the only new things are (a) where the tools come from, and
(b) that reaching an MCP server is inherently async, so every piece of this
script -- the agent node, building the graph, the main loop -- is async end to
end. There's no sync app.invoke() or tool call anywhere in this file.

Run it, then compare against section_updater.py: same requests, same
behavior. The proof this is really going over MCP (not secretly calling a
local function) is printed via print_trace below: update_section's result
string includes the MCP server process's own pid, which only shows up if you
look at the raw tool result -- not the model's paraphrased final reply.
"""

import asyncio
import os
import sys
from typing import Annotated

from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from section_updater import print_trace

load_dotenv(override=True)

SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "notes_mcp_server.py")

MCP_SERVERS = {
    "notes": {
        "command": sys.executable,
        "args": [SERVER_SCRIPT],
        "transport": "stdio",
    }
}

SYSTEM_PROMPT = (
    "You edit a markdown notes file made of ## sections: TODO, Ideas, Log. "
    "update_section always REPLACES the entire section's content, it cannot add or "
    "remove a single line on its own. So whenever the user asks to add an item, remove "
    "an item, or otherwise partially change a section, you MUST call read_section first "
    "to see what's currently there, then call update_section with the FULL new content "
    "(existing items plus your change, minus anything removed). "
    "Only skip read_section if the user already gave you the exact full content the "
    "section should end up with. Never guess or invent section content. "
    "Then confirm briefly what you changed."
)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def route_after_agent(state: State) -> str:
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END


async def build_app(tools):
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0).bind_tools(tools)

    async def agent(state: State) -> State:
        response = await model.ainvoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    # ToolNode runs each tool's .ainvoke() when the graph itself runs async (via
    # app.ainvoke()/.astream() below) -- required here, since an MCP-backed tool
    # only implements the async path; there's no local function to call directly.
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


async def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("MCP Section Updater. Tools are served by a separate process over MCP, not local Python. Type 'quit' to exit.\n")

    # get_tools() launches notes_mcp_server.py as a subprocess (per the "notes"
    # entry above), opens an MCP session to it, and asks it what tools it
    # offers -- this is tool DISCOVERY, not a hardcoded list. A new session is
    # opened per tool call afterward, so there's no long-lived connection to
    # manage ourselves.
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()
    print(f"[discovered {len(tools)} tool(s) from the MCP server: {[t.name for t in tools]}]\n")

    app = await build_app(tools)
    history = [SystemMessage(SYSTEM_PROMPT)]

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break

        history.append(HumanMessage(user_input))
        result = await app.ainvoke({"messages": history})
        history = result["messages"]
        print_trace(result)


if __name__ == "__main__":
    asyncio.run(main())
