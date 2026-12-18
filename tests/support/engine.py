"""Independent HTTP fixture; no Cook Python modules are installed or imported."""
import http.server
import json
import os
import pathlib
import signal
import socketserver
import subprocess
import sys
import time

home = pathlib.Path(__file__).parent
model = pathlib.Path(sys.argv[sys.argv.index("serve") + 1])
assert model.is_absolute() and model.is_dir()
assert (model / "tokenizer.json").is_file()
assert (model / "model.safetensors").is_file()
assert (model / "complete.json").is_file()
assert os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
hf_home = pathlib.Path(os.environ["HF_HOME"])
assert hf_home == model / ".huggingface"
assert pathlib.Path(os.environ["HF_HUB_CACHE"]) == hf_home / "hub"
(hf_home / "hub" / "metadata").write_text("offline metadata")
assert "HF_TOKEN" not in os.environ
assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
name = sys.argv[sys.argv.index("--served-model-name") + 1]
# One diagnostic per failed launch. A later attempt can succeed without
# consuming memory or changing the runtime or snapshot.
failures = home / f"{name}.failures"
if failures.exists():
    errors = failures.read_text().splitlines()
    if errors:
        failures.write_text("\n".join(errors[1:]))
        print(errors[0], file=sys.stderr)
        sys.exit(42)
if (home / "fail").exists():
    sys.exit(42)

(home / "engine-args.json").write_text(json.dumps(sys.argv[1:]))
(home / "observed-env.json").write_text(json.dumps({name: os.environ.get(name) for name in ["PYTHONPATH", "UV_INDEX", "VLLM_PLUGINS", "VLLM_METAL_BACKEND", "HF_ENDPOINT"]}))
with (home / "launches").open("a") as out:
    out.write("start\n")

worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
(home / "engine.pid").write_text(str(os.getpid()))
(home / "worker.pid").write_text(str(worker.pid))

def stop(signum, frame):
    worker.terminate()
    worker.wait()
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        request = {"method": self.command, "path": self.path, "headers": dict(self.headers), "body": body.decode()}
        with (home / "requests.jsonl").open("a") as out:
            out.write(json.dumps(request) + "\n")
        if self.path == "/health":
            self.send_response(503 if (home / "not-ready").exists() else 200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.headers.get("Authorization") != "Bearer " + os.environ["VLLM_API_KEY"]:
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.headers.get("x-test-log"):
            print("stdout", flush=True)
            print("stderr", file=sys.stderr, flush=True)
        if self.headers.get("x-test-delay"):
            time.sleep(float(self.headers["x-test-delay"]))
        if self.headers.get("x-test-stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
            self.wfile.flush()
            while not (home / "release-stream").exists():
                time.sleep(0.02)
            try:
                self.wfile.write(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        payload = json.dumps(request).encode()
        status = int(self.headers.get("x-test-status", "200"))
        if self.headers.get("x-test-native") == "error":
            payload = b'{ "error": {"message":"native problem","type":"invalid_request_error","param":null,"code":"invalid_parameter"} }\n'
        elif self.headers.get("x-test-native"):
            if self.path.startswith("/v1/messages"):
                payload = b'{ "id":"msg_test","type":"message","role":"assistant","model":"lfm3","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":1} }\n'
            else:
                payload = b'{ "id":"chatcmpl_test","object":"chat.completion","created":1,"model":"lfm3","choices":[{"index":0,"message":{"role":"assistant","content":"hello","refusal":null},"finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6} }\n'
        elif self.path == "/v1/chat/completions" and body:
            completion = json.loads(body)
            if completion.get("messages"):
                payload = json.dumps({"choices": [{"message": {
                    "role": "assistant",
                    "content": "reply: " + completion["messages"][0]["content"],
                    "reasoning_content": "private reasoning",
                }}]}).encode()
                if (home / "completion-body").exists():
                    payload = (home / "completion-body").read_bytes()
                if (home / "completion-status").exists():
                    status = int((home / "completion-status").read_text())
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("x-request-id", "engine-request")
        self.send_header("x-test-model", name)
        self.send_header("Connection", "x-private-hop")
        self.send_header("x-private-hop", "do-not-forward")
        self.send_header("Set-Cookie", "engine-cookie=secret")
        if self.headers.get("x-test-redirect"):
            self.send_header("Location", "http://127.0.0.1:1/private")
        self.end_headers()
        self.wfile.write(payload)

    do_POST = do_GET

    def log_message(self, *args):
        pass

class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

assert "--port" not in sys.argv
assert "--middleware" not in sys.argv
socket = sys.argv[sys.argv.index("--uds") + 1]
Server(socket, Handler).serve_forever()
