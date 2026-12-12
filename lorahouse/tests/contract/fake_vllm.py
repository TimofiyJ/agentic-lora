"""Minimal fake vLLM HTTP server for the live e2e test: ``python fake_vllm.py PORT``.

Implements ``/health``, ``/v1/load_lora_adapter``, ``/v1/unload_lora_adapter`` and
``/v1/chat/completions``; ``GET /state`` returns the resident LoRAs and the load log.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE: dict[str, list] = {"resident": [], "loads": []}


class Handler(BaseHTTPRequestHandler):
    """Request handler for the fake endpoints."""

    def _send(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {})
        elif self.path == "/state":
            self._send(200, STATE)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/load_lora_adapter":
            STATE["loads"].append([body["lora_name"], body["lora_path"]])
            if body["lora_name"] not in STATE["resident"]:
                STATE["resident"].append(body["lora_name"])
            self._send(200, "Success")
        elif self.path == "/v1/unload_lora_adapter":
            if body["lora_name"] in STATE["resident"]:
                STATE["resident"].remove(body["lora_name"])
            self._send(200, "Success")
        elif self.path == "/v1/chat/completions":
            self._send(200, {"choices": [{"message": {"role": "assistant", "content": f"from {body['model']}"}}]})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args: object) -> None:
        """Silence per-request logging."""


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
