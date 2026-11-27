#!/usr/bin/env python3
"""Forward Responses API requests to a vLLM server, rewriting the Codex
`agent_message` input items (sub-agent task hand-offs and results) into
plain user messages, which vLLM's request parser accepts.

    scripts/agentmsg_proxy.py --listen 172.17.0.1:18001 --upstream http://172.17.0.1:18000
"""
import argparse, http.client, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


def rewrite(body: dict) -> int:
    n = 0
    items = body.get("input")
    if not isinstance(items, list):
        return 0
    for i, it in enumerate(items):
        if isinstance(it, dict) and it.get("type") == "agent_message":
            parts = []
            for c in it.get("content") or []:
                parts.append(c.get("text") or c.get("encrypted_content") or "")
            head = f"[agent message from {it.get('author')} to {it.get('recipient')}]\n"
            items[i] = {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": head + "".join(parts)}]}
            n += 1
    return n


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream = None

    def _forward(self, body):
        u = urlsplit(self.upstream)
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(self.command, self.path, body=body, headers=headers)
        resp = conn.getresponse()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
        conn.close()
        self.close_connection = True

    def do_GET(self):
        self._forward(None)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.rstrip("/").endswith("/responses"):
            try:
                body = json.loads(raw)
                n = rewrite(body)
                if n:
                    raw = json.dumps(body).encode()
                    sys.stderr.write(f"rewrote {n} agent_message item(s)\n")
            except ValueError:
                pass
        self._forward(raw)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="172.17.0.1:18001")
    ap.add_argument("--upstream", default="http://172.17.0.1:18000")
    a = ap.parse_args()
    Handler.upstream = a.upstream
    host, port = a.listen.rsplit(":", 1)
    ThreadingHTTPServer((host, int(port)), Handler).serve_forever()
