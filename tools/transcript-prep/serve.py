#!/usr/bin/env python3
"""Local helper for the OHD transcript prep tool. Standard library only.

    python3 tools/transcript-prep/serve.py

Opens the tool in your browser from this computer and adds two things the plain page
cannot do by itself:

  * Save straight into this site's _data folder (transcripts/*.csv and filters.csv).
  * Relay requests to AI services that do not accept requests from a web page
    (some campus gateways and local models).

It listens on this computer only (127.0.0.1). Stop it with Ctrl+C.
"""

import argparse
import json
import os
import sys
import socket
import threading
import urllib.error
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.abspath(os.path.join(TOOL_DIR, "..", ".."))
DATA_DIR = os.path.join(SITE_DIR, "_data")
MAX_BODY = 64 * 1024 * 1024
RELAY_TIMEOUT = 330  # seconds; the page itself gives up on a request after 300


def safe_data_path(relative):
    """A path the tool may write, or None: .csv files inside _data/, and .csv or .md files
    inside _processing/ (the record of how the files were made; Jekyll does not publish it)."""
    relative = str(relative).replace("\\", "/")
    for folder, endings in (("_data", (".csv",)), ("_processing", (".csv", ".md"))):
        if relative.startswith(folder + "/") and relative.endswith(endings):
            root = os.path.join(SITE_DIR, folder)
            target = os.path.abspath(os.path.join(SITE_DIR, relative))
            if os.path.commonpath([target, root]) == root:
                return target
    return None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=TOOL_DIR, **kwargs)

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def reply(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page stopped waiting (Stop was pressed, or the tab was closed)

    def from_this_page(self):
        # Browsers do not let other websites send this header here without permission,
        # which this server never gives.
        host = (self.headers.get("Host") or "").split(":")[0]
        return self.headers.get("X-OHD-Prep") == "1" and host in ("127.0.0.1", "localhost")

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            return None
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            return None

    def do_GET(self):
        if self.path.split("?")[0] == "/api/ping":
            if not self.from_this_page():
                return self.reply(403, {"ok": False})
            return self.reply(200, {"ok": True, "site": SITE_DIR, "has_data": os.path.isdir(DATA_DIR)})
        return super().do_GET()

    def do_POST(self):
        if not self.from_this_page():
            return self.reply(403, {"error": "Not allowed."})
        payload = self.read_json()
        if payload is None:
            return self.reply(400, {"error": "Bad request."})
        route = self.path.split("?")[0]
        if route == "/api/save":
            return self.save(payload)
        if route == "/api/relay":
            return self.relay(payload)
        return self.reply(404, {"error": "Not found."})

    def save(self, payload):
        files = payload.get("files") or []
        targets = []
        for item in files:
            target = safe_data_path(item.get("path", ""))
            if target is None:
                return self.reply(400, {"error": "Refused to write outside _data and _processing: %s" % item.get("path")})
            targets.append((item["path"], target, item.get("text", "")))
        existing = [path for path, target, _ in targets if os.path.exists(target)]
        if existing and not payload.get("overwrite"):
            return self.reply(409, {"existing": existing})
        for path, target, text in targets:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
        return self.reply(200, {"saved": [path for path, _, _ in targets], "site": SITE_DIR})

    def relay(self, payload):
        url = str(payload.get("url", ""))
        parsed = urlparse(url)
        local = parsed.hostname in ("localhost", "127.0.0.1")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
            return self.reply(400, {"error": "Only https addresses (or a model on this computer) can be relayed."})
        body = payload.get("body")
        request = urllib.request.Request(
            url,
            data=body.encode("utf-8") if isinstance(body, str) else None,
            method=str(payload.get("method") or "GET").upper(),
        )
        for name, value in (payload.get("headers") or {}).items():
            if name.lower() not in ("host", "content-length", "origin", "referer", "anthropic-dangerous-direct-browser-access"):
                request.add_header(name, str(value))
        try:
            with urllib.request.urlopen(request, timeout=RELAY_TIMEOUT) as response:
                status, data, headers = response.status, response.read(), response.headers
        except urllib.error.HTTPError as error:
            status, data, headers = error.code, error.read(), error.headers
        except (TimeoutError, socket.timeout):
            return self.reply(504, {"error": {"message": "%s did not answer within %d seconds." % (parsed.netloc, RELAY_TIMEOUT)}})
        except Exception as error:  # no connection, bad address
            return self.reply(502, {"error": {"message": "Could not reach %s: %s" % (parsed.netloc, error)}})
        try:
            self.send_response(status)
            self.send_header("Content-Type", headers.get("Content-Type", "application/json"))
            if headers.get("Retry-After"):
                self.send_header("Retry-After", headers.get("Retry-After"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page stopped waiting (Stop was pressed, or the tab was closed)


def main():
    parser = argparse.ArgumentParser(description="Run the OHD transcript prep tool on this computer.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit("Port %d is in use. Try: python3 serve.py --port %d" % (args.port, args.port + 1))
    address = "http://127.0.0.1:%d/" % args.port
    print("OHD transcript prep is running at %s" % address)
    print("Saving into: %s" % DATA_DIR)
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
