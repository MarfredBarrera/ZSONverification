"""HTTP server around one ``Verifier``: /health, /verify, /name, /detect (JSON, protocol 1)."""
import argparse
import json
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from perception import select
from perception.client import Verifier
from perception.jev import APPROACH_LOOKALIKES, JEV_DIR, JEV_GATE
from perception.images import decode

PROTOCOL = 1


class BadRequest(ValueError):
    pass


def parse_request(body):
    """The /verify arguments from a JSON body."""
    try:
        request = json.loads(body)
    except ValueError as error:
        raise BadRequest(f"body is not JSON: {error}")
    if not isinstance(request, dict):
        raise BadRequest("body must be a JSON object")
    if request.get("protocol") != PROTOCOL:
        raise BadRequest(f"protocol {request.get('protocol')!r} != server protocol {PROTOCOL}")
    missing = [key for key in ("image", "mask", "target") if not request.get(key)]
    if missing:
        raise BadRequest(f"missing field(s): {', '.join(missing)}")
    try:
        image, mask = decode(request["image"]), decode(request["mask"], "L")
    except Exception as error:
        raise BadRequest(f"bad image or mask: {type(error).__name__}: {error}")
    vocabulary = request.get("vocabulary")
    if vocabulary is not None and not (isinstance(vocabulary, list) and all(isinstance(v, str) for v in vocabulary)):
        raise BadRequest("vocabulary must be a list of strings")
    return {"request_id": request.get("request_id"), "image": image, "mask": mask,
            "target": str(request["target"]), "vocabulary": vocabulary}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            return self._reply(404, {"ok": False, "error": f"unknown path {self.path}"})
        workers = self.server.verifier.alive()
        ok = all(workers.values())
        self._reply(200 if ok else 503, {"ok": ok, "protocol": PROTOCOL, "settings": self.server.settings,
                                         "workers": workers})

    def do_POST(self):
        if self.path == "/name":
            return self._name()
        if self.path == "/detect":
            return self._detect()
        if self.path != "/verify":
            return self._reply(404, {"ok": False, "error": f"unknown path {self.path}"})
        start, record = time.time(), {"request_id": None}
        try:
            request = parse_request(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            record.update(request_id=request["request_id"], target=request["target"])
            verdict = self.server.verifier.verify(request["image"], request["mask"], request["target"],
                                                  request["vocabulary"])
        except BadRequest as error:
            status, reply = 400, {"ok": False, "error": str(error)}
        except Exception as error:
            traceback.print_exc()
            status, reply = 500, {"ok": False, "error": f"{type(error).__name__}: {error}"}
        else:
            status, reply = 200, {"ok": True, "verdict": verdict.summary()}
            record.update(accepted=verdict.accepted, label=verdict.label, judged=verdict.judged,
                          verdict_status=verdict.status, source=verdict.source, gate=verdict.gate, jev=verdict.jev)
        record.update(status=status, error=reply.get("error"), latency_s=round(time.time() - start, 3))
        self.server.log(record)
        self._reply(status, reply)

    def _name(self):
        start, record = time.time(), {"request_id": None, "path": "/name"}
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            request = parse_request(body)
            verifier = self.server.verifier
            record.update(request_id=request["request_id"], target=request["target"])
            answer = verifier._jev_name(request["image"], request["mask"], request["target"], "approach")
            scores = None
            if json.loads(body).get("sam3"):
                vocabulary = select.competitors(request["vocabulary"] or verifier.vocabulary, request["target"])
                scores = verifier.classify(request["image"], request["mask"], vocabulary)
        except BadRequest as error:
            status, reply = 400, {"ok": False, "error": str(error)}
        except Exception as error:
            traceback.print_exc()
            status, reply = 500, {"ok": False, "error": f"{type(error).__name__}: {error}"}
        else:
            status, reply = 200, {"ok": True, "jev": answer, "sam3_scores": scores}
        record.update(status=status, error=reply.get("error"), latency_s=round(time.time() - start, 3))
        self.server.log(record)
        self._reply(status, reply)

    def _detect(self):
        start, record = time.time(), {"request_id": None, "path": "/detect"}
        try:
            raw = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            target = raw["target"]
            record.update(request_id=raw.get("request_id"), target=target)
            verifier = self.server.verifier
            vocabulary = select.competitors(verifier.vocabulary, target)
            words = [target] + [w for w in APPROACH_LOOKALIKES.get(target, []) if w in vocabulary]
            found = verifier.candidates(decode(raw["image"]), words, vocabulary, float(raw.get("min_score", 0.3)))
        except (KeyError, ValueError) as error:
            status, reply = 400, {"ok": False, "error": str(error)}
        except Exception as error:
            traceback.print_exc()
            status, reply = 500, {"ok": False, "error": f"{type(error).__name__}: {error}"}
        else:
            status, reply = 200, {"ok": True, "candidates": found}
            record.update(n=len(found))
        record.update(status=status, error=reply.get("error"), latency_s=round(time.time() - start, 3))
        self.server.log(record)
        self._reply(status, reply)

    def log_message(self, *args):
        pass

    def _reply(self, status, reply):
        body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class VerifierServer(HTTPServer):
    """Single-threaded HTTP server around one ``Verifier``; ``port=0`` picks a free port."""

    def __init__(self, verifier, settings, host="127.0.0.1", port=8770, log_dir=None):
        super().__init__((host, port), _Handler)
        self.verifier, self.settings = verifier, settings
        self.requests = Path(log_dir) / "requests.jsonl" if log_dir else None

    def watch_workers(self, period=5.0):
        """Stop serving when a model worker dies."""
        def watch():
            while not self.stopped.wait(period):
                workers = self.verifier.alive()
                if not all(workers.values()):
                    print(f"perception worker died: {workers}; stopping", flush=True)
                    self.worker_died = True
                    self.shutdown()
                    return

        self.stopped, self.worker_died = threading.Event(), False
        threading.Thread(target=watch, daemon=True).start()

    def log(self, record):
        print(json.dumps(record), flush=True)
        if self.requests:
            with self.requests.open("a") as stream:
                stream.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")


def _call(url, path, payload=None, timeout=30.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return json.loads(error.read())


def serve(argv):
    parser = argparse.ArgumentParser(prog="python -m perception.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--selector", choices=("jev_sam3",), default="jev_sam3")
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/perception_server"))
    args = parser.parse_args(argv)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    with Verifier(gpu=args.gpu, log_dir=args.log_dir) as verifier:
        settings = {"selector": "jev_sam3", "vocabulary": verifier.vocabulary, "gpu": args.gpu, "jev_gate": JEV_GATE,
                    "jev_model": JEV_DIR, "jev_threshold": verifier.jev_gate.threshold, "multiview": True}
        server = VerifierServer(verifier, settings, args.host, args.port, args.log_dir)
        print(f"perception server on http://{args.host}:{server.server_port} {json.dumps(settings)}", flush=True)
        server.watch_workers()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.stopped.set()
            server.server_close()
    if server.worker_died:
        sys.exit(1)


def ping(argv):
    parser = argparse.ArgumentParser(prog="python -m perception.server ping")
    parser.add_argument("url")
    print(json.dumps(_call(parser.parse_args(argv).url, "/health"), indent=1))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ping":
        return ping(argv[1:])
    serve(argv)


if __name__ == "__main__":
    main()
