import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer

import pytest

from kyh_debug.server import DebugRequestHandler


@pytest.fixture
def running_server() -> Iterator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), DebugRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    yield port
    server.shutdown()
    thread.join()


def _get(port: int, path: str) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _post(port: int, path: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_static_root_serves_index_html(running_server: int) -> None:
    req = urllib.request.Request(f"http://127.0.0.1:{running_server}/")
    with urllib.request.urlopen(req) as resp:  # noqa: S310
        assert resp.status == 200
        assert b"<html" in resp.read().lower()


def test_full_route_cycle(running_server: int) -> None:
    port = running_server

    status, state = _post(port, "/api/sessions", {"data": "demo", "kernel": "naive_bayes"})
    assert status == 200
    session_id = state["session_id"]
    assert state["can_undo"] is False

    status, state = _get(port, f"/api/sessions/{session_id}")
    assert status == 200

    attr_id = state["next_question"]["attribute_id"]
    status, state = _post(
        port,
        f"/api/sessions/{session_id}/answer",
        {"attribute_id": attr_id, "answer": "yes"},
    )
    assert status == 200
    assert state["can_undo"] is True

    status, state = _post(port, f"/api/sessions/{session_id}/undo", {})
    assert status == 200
    assert state["can_undo"] is False

    object_id = state["ranked"][0]["object_id"]
    status, detail = _get(port, f"/api/sessions/{session_id}/candidate/{object_id}")
    assert status == 200
    assert detail["object_id"] == object_id


def test_unknown_session_id_is_404(running_server: int) -> None:
    status, body = _get(running_server, "/api/sessions/does-not-exist")
    assert status == 404
    assert "error" in body


def test_unknown_data_is_400(running_server: int) -> None:
    status, body = _post(running_server, "/api/sessions", {"data": "not_real"})
    assert status == 400
    assert "error" in body


def test_missing_data_field_is_400(running_server: int) -> None:
    status, body = _post(running_server, "/api/sessions", {})
    assert status == 400
    assert "error" in body


def test_malformed_json_body_is_400(running_server: int) -> None:
    req = urllib.request.Request(
        f"http://127.0.0.1:{running_server}/api/sessions",
        data=b"not json",
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req)  # noqa: S310
    assert exc_info.value.code == 400
