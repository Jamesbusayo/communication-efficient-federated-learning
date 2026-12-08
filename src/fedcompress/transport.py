"""Minimal HTTP transport for private research networks, not production serving."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json


class RemoteWorker:
    def __init__(self, url, client_id, cfg):
        self.url = url.rstrip("/")
        with urlopen(self.url+"/health", timeout=30) as r:
            health = json.load(r)
        if health != {"client_id": client_id, "config_id": cfg.identity(), "last_round": 0}:
            raise ValueError(f"Worker {client_id} configuration mismatch or worker already used")

    def train(self, packet, round_id):
        req = Request(self.url+"/train", data=packet, method="POST", headers={
            "Content-Type": "application/octet-stream", "X-Round": str(round_id)})
        # No retries: residual state changes once a worker accepts a round.
        with urlopen(req, timeout=1800) as r:
            return r.read(), int(r.headers["X-Samples"]), float(r.headers["X-Train-Loss"])


def serve(worker, host, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404); return
            payload = json.dumps({"client_id": worker.client_id, "config_id": worker.cfg.identity(),
                                  "last_round": worker.last_round}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)

        def do_POST(self):
            if self.path != "/train":
                self.send_error(404); return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size != 9 + 4*worker.n_params:
                    raise ValueError("Expected a complete dense global model packet")
                round_id = int(self.headers["X-Round"])
                if not 1 <= round_id <= worker.cfg.rounds:
                    raise ValueError("Invalid round")
                packet = self.rfile.read(size)
                out, n, loss = worker.train(packet, round_id)
            except (ValueError, KeyError) as e:
                self.send_error(400, str(e)); return
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(out))); self.send_header("X-Samples", str(n))
            self.send_header("X-Train-Loss", str(loss)); self.end_headers(); self.wfile.write(out)

    with HTTPServer((host, port), Handler) as server:
        print(f"Worker {worker.client_id} listening on {host}:{port}", flush=True)
        server.serve_forever()
