#!/usr/bin/env python3
"""
Minimal OpenAI-compatible /v1/embeddings server backed by sentence-transformers.

Usage:
    python tensorrt_embedding_server.py <hf_model_id_or_path> <port>

Used by the TensorRT backend to serve embeddings without TRT-LLM optimization,
which does not natively support encoder-only models. Intentionally simple —
no production hardening needed for this testing role.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

from sentence_transformers import SentenceTransformer

model_name = sys.argv[1]
port = int(sys.argv[2])

print(f"[embedding] Loading {model_name} ...", flush=True)
_model = SentenceTransformer(model_name)
print(f"[embedding] Ready on port {port}", flush=True)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/v1/embeddings":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            texts = body["input"]
            if isinstance(texts, str):
                texts = [texts]
            vectors = _model.encode(texts, normalize_embeddings=True).tolist()
            self._send(200, {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": v}
                    for i, v in enumerate(vectors)
                ],
                "model": body.get("model", model_name),
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            })
        else:
            self._send(404, {"error": "not found"})

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


HTTPServer(("0.0.0.0", port), _Handler).serve_forever()
