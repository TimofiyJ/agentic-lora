"""Entry point: ``python -m lorahouse.mcp [--http] [--host H] [--port P]``.

stdio (default) calls the API with ``LORAHOUSE_API_KEY``. ``--http`` serves streamable
HTTP and forwards each caller's ``Authorization: Bearer lh_…`` header instead.
"""

import argparse
import os
import sys

from lorahouse.mcp.server import build_server

DEFAULT_URL = "http://localhost:8080"


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the server until the transport closes.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m lorahouse.mcp", description="LoRA House MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--host", default=os.environ.get("LH_MCP_HOST", "0.0.0.0"), help="HTTP bind host")
    parser.add_argument("--port", type=int, default=8090, help="HTTP port (default 8090)")
    parser.add_argument("--path", default="/mcp", help="HTTP endpoint path (default /mcp)")
    args = parser.parse_args(argv)

    base_url = os.environ.get("LORAHOUSE_URL", DEFAULT_URL)
    if args.http:
        if os.environ.get("LORAHOUSE_API_KEY"):
            print("lorahouse.mcp: --http ignores LORAHOUSE_API_KEY; callers send their own key", file=sys.stderr)
        server = build_server(base_url, forward_auth=True)
        server.run(
            "streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path=args.path,
            stateless_http=True,
            json_response=True,
        )
        return 0

    api_key = os.environ.get("LORAHOUSE_API_KEY") or None
    if api_key is None:
        print("lorahouse.mcp: LORAHOUSE_API_KEY is not set; only public read tools will work", file=sys.stderr)
    build_server(base_url, api_key=api_key).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
