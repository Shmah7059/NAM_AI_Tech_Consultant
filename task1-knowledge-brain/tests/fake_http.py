from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    monotonic_ts: float


@dataclass
class FakeServerHandle:
    base_url: str
    requests: list[RecordedRequest] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _server: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def count_paths(self, prefix: str = "/support/solutions/articles/") -> list[str]:
        with self.lock:
            return [r.path for r in self.requests if r.path.startswith(prefix)]


HandlerFn = Callable[
    [str, dict[str, str]],
    tuple[int, dict[str, str], bytes],
]


def start_fake_server(handler_fn: HandlerFn) -> FakeServerHandle:
    handle = FakeServerHandle(base_url="")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            now = time.monotonic()
            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            with handle.lock:
                handle.requests.append(
                    RecordedRequest(
                        method="GET",
                        path=self.path,
                        headers=headers_lower,
                        monotonic_ts=now,
                    )
                )
            status, resp_headers, body = handler_fn(self.path, headers_lower)
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    handle.base_url = f"http://127.0.0.1:{port}"
    handle._server = server
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    handle._thread = thread
    thread.start()
    return handle
