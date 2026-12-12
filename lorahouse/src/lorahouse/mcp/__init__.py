"""MCP server (MCPServer, formerly FastMCP) over the REST API, stdio and streamable HTTP (spec §8).

Owner: workstream D. Run with ``python -m lorahouse.mcp [--http]``.
"""

from lorahouse.mcp.server import build_server

__all__ = ["build_server"]
