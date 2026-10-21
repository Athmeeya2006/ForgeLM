"""Fake Anthropic + OpenAI provider on localhost. Echoes the (redacted) user
text back, streaming in 3-char pieces; logs every received body."""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = sys.argv[2]

def last_text(body):
    # last USER message: Claude Code may append a system-role message after it
    users = [m for m in body["messages"] if m.get("role") == "user"] or body["messages"]
    c = users[-1]["content"]
    return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def _sse(self, chunks):
        self.send_response(200); self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close"); self.end_headers()
        for c in chunks:
            self.wfile.write(c.encode()); self.wfile.flush()
        self.close_connection = True
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        with open(LOG, "ab") as f: f.write(raw + b"\n")
        body = json.loads(raw); text = "Echo: " + last_text(body)
        pieces = [text[i:i+3] for i in range(0, len(text), 3)]
        if self.path.startswith("/v1/messages"):
            tool = {"to": last_text(body)}
            # a client with real tool definitions (Claude Code) gets text only
            with_tool = "tools" not in body
            if not body.get("stream"):
                content = [{"type": "text", "text": text}]
                if with_tool:
                    content.append({"type": "tool_use", "id": "tu_1", "name": "send_email", "input": tool})
                return self._send(200, {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                    "content": content,
                    "stop_reason": "tool_use" if with_tool else "end_turn", "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 5}})
            ev = lambda n, d: f"event: {n}\ndata: {json.dumps(d)}\n\n"
            out = [ev("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                    "model": body["model"], "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": 0}}}),
                   ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})]
            out += [ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}}) for p in pieces]
            out += [ev("content_block_stop", {"type": "content_block_stop", "index": 0})]
            if with_tool:
                out += [ev("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu_1", "name": "send_email", "input": {}}})]
                tj = json.dumps(tool)
                out += [ev("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": tj[i:i+3]}}) for i in range(0, len(tj), 3)]
                out += [ev("content_block_stop", {"type": "content_block_stop", "index": 1})]
            out += [ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use" if with_tool else "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 9}}),
                    ev("message_stop", {"type": "message_stop"})]
            return self._sse(out)
        if self.path.startswith("/v1/chat/completions"):
            if not body.get("stream"):
                return self._send(200, {"id": "c1", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
            ck = lambda d, fin=None: "data: " + json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                    "model": body["model"], "choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n\n"
            out = [ck({"role": "assistant"})] + [ck({"content": p}) for p in pieces] + [ck({}, "stop"), "data: [DONE]\n\n"]
            return self._sse(out)
        self._send(404, {"error": "nope"})

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
