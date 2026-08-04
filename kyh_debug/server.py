"""Stdlib-only HTTP server for the kyh_debug live session UI: a small JSON
API over SessionManager, plus static file serving for the frontend. No
framework -- 5 API routes doesn't need one. See
docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

import argparse
import contextlib
import json
import re
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from kyh_debug.sessions import SessionManager

_STATIC_DIR = Path(__file__).parent / "static"
_CONTENT_TYPES = {".html": "text/html", ".css": "text/css", ".js": "application/javascript"}

_SESSIONS_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)$")
_ANSWER_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/answer$")
_UNDO_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/undo$")
_CANDIDATE_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/candidate/(?P<object_id>[^/]+)$")

# ponytail: module-level singleton -- one process, one in-memory registry;
# no dependency injection needed for a local single-developer debug tool.
_manager = SessionManager()


class DebugRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        try:
            self._route_get()
        except Exception as exc:  # noqa: BLE001 -- last-resort 500, see spec's error handling
            self._error(500, str(exc))

    def _route_get(self) -> None:
        match = _CANDIDATE_RE.match(self.path)
        if match:
            self._handle(lambda m=match: _manager.candidate_cells(m["id"], m["object_id"]))
            return
        match = _SESSIONS_RE.match(self.path)
        if match:
            self._handle(lambda m=match: _manager.state(m["id"]))
            return
        self._serve_static()

    def do_POST(self) -> None:
        try:
            self._route_post()
        except Exception as exc:  # noqa: BLE001 -- last-resort 500, see spec's error handling
            self._error(500, str(exc))

    def _route_post(self) -> None:  # noqa: PLR0911
        if self.path == "/api/sessions":
            body = self._read_json()
            if body is None:
                return
            data, kernel = body.get("data"), body.get("kernel", "naive_bayes")
            if not isinstance(data, str) or not isinstance(kernel, str):
                self._error(400, "missing required field: data/kernel")
                return
            self._handle(lambda: _manager.create(data, kernel), not_found_status=400)
            return

        match = _ANSWER_RE.match(self.path)
        if match:
            body = self._read_json()
            if body is None:
                return
            attribute_id, answer = body.get("attribute_id"), body.get("answer")
            if not isinstance(attribute_id, str) or not isinstance(answer, str):
                self._error(400, "missing required field: attribute_id/answer")
                return
            self._handle(lambda m=match: _manager.answer(m["id"], attribute_id, answer))
            return

        match = _UNDO_RE.match(self.path)
        if match:
            self._handle(lambda: _manager.undo(match["id"]))
            return

        self._error(404, f"no such route: {self.path}")

    def _handle(
        self, call: Callable[[], dict[str, Any]], *, not_found_status: int = 404
    ) -> None:
        try:
            self._respond(200, call())
        except KeyError as exc:
            self._error(not_found_status, f"not found: {exc}")

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._error(400, "malformed JSON body")
            return None
        if not isinstance(body, dict):
            self._error(400, "JSON body must be an object")
            return None
        return body

    def _serve_static(self) -> None:
        rel = "index.html" if self.path == "/" else self.path.lstrip("/")
        path = (_STATIC_DIR / rel).resolve()
        if not path.is_relative_to(_STATIC_DIR.resolve()) or not path.is_file():
            self._error(404, f"no such file: {self.path}")
            return
        content_type = _CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._respond(status, {"error": message})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401
        pass  # ponytail: silence the default access log; not needed for a local debug tool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Know-Your-Health live debug web UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="don't auto-open a browser tab")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DebugRequestHandler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"kyh-debug serving at {url}")
    if not args.no_open:
        webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
