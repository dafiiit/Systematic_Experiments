"""Two transports for the same API:

* ``serve_http`` — web app at http://127.0.0.1:<port> (API + built UI)
* ``serve_stdio`` — newline-delimited JSON on stdin/stdout, used by the Tauri
  desktop app as a sidecar (no network port involved)
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .api import Api
from .store import Store, dumps

WEBUI_DIR = Path(__file__).parent / "webui"


def json_safe(o: Any) -> Any:
    """Replace NaN/inf (invalid JSON) with null, recursively."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def _make_handler(api: Api, static_dir: Path | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "sx"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            if os.environ.get("SX_HTTP_LOG"):
                super().log_message(fmt, *args)

        def _send(self, status: int, payload: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(payload)

        def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight for the vite dev server
            self._send(204, b"", "text/plain")

        def _api(self, method: str) -> None:
            body = None
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                try:
                    body = json.loads(self.rfile.read(n))
                except json.JSONDecodeError:
                    self._send(400, b'{"error":"invalid json"}', "application/json")
                    return
            status, data = api.handle(method, self.path, body)
            self._send(status, dumps(json_safe(data)).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/"):
                return self._api("GET")
            if static_dir is None or not static_dir.exists():
                self._send(200, b"<h1>sx</h1><p>The web UI is not built. Run <code>npm run build</code> in <code>web/</code>.</p>", "text/html")
                return
            rel = self.path.split("?", 1)[0].lstrip("/") or "index.html"
            f = (static_dir / rel).resolve()
            if not str(f).startswith(str(static_dir.resolve())) or not f.is_file():
                f = static_dir / "index.html"
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            self._send(200, f.read_bytes(), ctype)

        def do_POST(self) -> None:  # noqa: N802
            self._api("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._api("PUT")

    return Handler


def serve_http(store: Store, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False, static_dir: Path | None = None) -> None:
    api = Api(store)
    httpd = ThreadingHTTPServer((host, port), _make_handler(api, static_dir or WEBUI_DIR))
    url = f"http://{host}:{port}"
    print(f"sx web UI on {url}  (workspace: {store.root})", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def serve_stdio(store: Store) -> None:
    """One JSON request per line in, one JSON response per line out.

    Request:  {"id": 1, "method": "GET", "path": "/api/runs?kind=trial", "body": null}
    Response: {"id": 1, "status": 200, "data": {...}}
    Anything the API code prints goes to stderr so stdout stays a clean channel.
    """
    from . import selfupdate

    selfupdate.mode["kind"] = "stdio"
    out = sys.stdout
    sys.stdout = sys.stderr
    api = Api(store)
    lock = threading.Lock()
    out.write(dumps({"id": 0, "status": 200, "data": {"ready": True, "workspace": str(store.root)}}) + "\n")
    out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        status, data = api.handle(req.get("method", "GET"), req.get("path", "/"), req.get("body"))
        payload = dumps({"id": req.get("id"), "status": status, "data": json_safe(data)})
        with lock:
            out.write(payload + "\n")
            out.flush()
