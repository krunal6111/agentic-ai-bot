"""
Exercise 6: MCP Tool Server.

Serves the exact same read_section/update_section logic section_updater.py
uses as local @tool functions -- but over MCP (stdio transport) instead of a
direct Python function call. mcp_section_updater.py launches this file as a
subprocess and talks to it over MCP; it isn't meant to be run standalone,
though `python notes_mcp_server.py` works fine for a sanity check (it'll just
sit there waiting for an MCP client on stdin).

Each tool prints to stderr when it runs -- stdout is the MCP wire protocol
itself, so anything we print for humans has to go to stderr instead. That
print is also how we prove, from the client side, that a tool call really
crossed into this separate process instead of just calling a local function.
"""

import os
import sys

from mcp.server.fastmcp import FastMCP

NOTES_PATH = os.path.join(os.path.dirname(__file__), "notes.md")

mcp = FastMCP("notes")


@mcp.tool()
def update_section(section_name: str, new_content: str) -> str:
    """Replace the contents of a markdown '## section_name' section in notes.md with new_content."""
    print(f"[mcp-server pid={os.getpid()}] update_section({section_name!r}) called", file=sys.stderr)

    with open(NOTES_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    header = f"## {section_name}"
    start = text.find(header)
    if start == -1:
        return f"Section '{section_name}' not found in notes.md"

    body_start = start + len(header)
    next_header = text.find("\n## ", body_start)
    body_end = next_header if next_header != -1 else len(text)

    updated = text[:body_start] + "\n\n" + new_content.strip() + "\n\n" + text[body_end:].lstrip("\n")

    with open(NOTES_PATH, "w", encoding="utf-8") as f:
        f.write(updated.rstrip() + "\n")

    return f"Updated section '{section_name}'."


@mcp.tool()
def read_section(section_name: str) -> str:
    """Return the current contents of a markdown '## section_name' section in notes.md."""
    print(f"[mcp-server pid={os.getpid()}] read_section({section_name!r}) called", file=sys.stderr)

    with open(NOTES_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    header = f"## {section_name}"
    start = text.find(header)
    if start == -1:
        return f"Section '{section_name}' not found in notes.md"

    body_start = start + len(header)
    next_header = text.find("\n## ", body_start)
    body_end = next_header if next_header != -1 else len(text)

    content = text[body_start:body_end].strip()
    return content if content else "(empty)"


if __name__ == "__main__":
    mcp.run(transport="stdio")
