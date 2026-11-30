"""
Exercise 6: MCP Tool Server.

Serves the exact same read_section/update_section logic section_updater.py
uses as local @tool functions -- but over MCP (stdio transport) instead of a
direct Python function call. mcp_section_updater.py launches this file as a
subprocess and talks to it over MCP; it isn't meant to be run standalone,
though `python notes_mcp_server.py` works fine for a sanity check (it'll just
sit there waiting for an MCP client on stdin).

Each tool also prints to stderr when it runs, for anyone watching this
process's own console. But subprocess stderr inheritance through nested async
process spawning turned out to be unreliable across Windows terminals (showed
up fine in some, not in others, on the same machine) -- not something worth
depending on. So the real proof that a tool call crossed into this separate
process is baked into each tool's RETURN VALUE instead: it includes this
process's pid, which travels back through the actual MCP result and is
guaranteed to arrive (unlike a side-channel console print). The client prints
the full message trace so you actually see that raw result, not just the
model's paraphrased summary of it.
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

    return f"[served by mcp-server pid={os.getpid()}] Updated section '{section_name}'."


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

    # NOTE: unlike update_section's confirmation string, this return value is
    # real section content the model may later copy verbatim into an
    # update_section call -- tagging it with a pid prefix would risk that
    # marker getting written back into notes.md as if it were data. Left
    # untouched; print_trace still shows this came from read_section via the
    # ToolMessage's own .name, which is proof enough of which tool ran.
    content = text[body_start:body_end].strip()
    return content if content else "(empty)"


if __name__ == "__main__":
    mcp.run(transport="stdio")
