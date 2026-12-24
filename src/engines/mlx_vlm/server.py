"""One offline MLX-VLM model per Cook socket, with text chat only."""

import json
import os
import secrets
import select
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler
from socketserver import UnixStreamServer
from typing import Literal

import mlx.core as mx
from jinja2 import TemplateError
from mlx_vlm import load, stream_generate
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Text(Input):
    type: Literal["text"]
    text: str


class Message(Input):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[Text]
    reasoning_content: str | None = None


class StreamOptions(Input):
    include_usage: bool = False


class Chat(Input):
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    n: Literal[1] = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    reasoning_effort: Literal["none", "low", "high", "xhigh"] = "high"
    max_tokens: int | None = Field(None, gt=0)
    max_completion_tokens: int | None = Field(None, gt=0)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=0, lt=248320)


# MLX work stays on the thread that loaded the model. Requests queue on the
# socket and never share generation state or a prompt cache.
class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # Keep request data out of the model log.

    def respond(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def error(self, status, message):
        kind = "server_error" if status >= 500 else "invalid_request_error"
        self.respond(status, {"error": {"type": kind, "message": message}})

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok"})
        else:
            self.error(404, "Unknown endpoint")

    def do_POST(self):
        auth = self.headers.get("Authorization", "").encode()
        if not secrets.compare_digest(auth, bearer):
            return self.error(401, "Invalid engine key")
        if self.path.partition("?")[0] != "/v1/chat/completions":
            return self.error(404, "MLX-VLM serves chat completions only")
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 8 or int(length) > 16 * 1024 * 1024:
            return self.error(400, "Invalid request length")
        try:
            chat = Chat.model_validate_json(self.rfile.read(int(length)))
        except ValidationError as exc:
            # Don't echo request data or the value of an unrecognized option.
            field = exc.errors(include_input=False, include_context=False)[0]["loc"]
            if field and field[0] in Chat.model_fields:
                return self.error(400, f"Invalid {field[0]} for MLX-VLM text chat")
            return self.error(400, "Invalid or unsupported chat request field")
        if chat.model not in (None, name):
            return self.error(404, "Unknown model")
        if chat.max_tokens and chat.max_completion_tokens:
            return self.error(400, "Specify only one completion token limit")

        effort = "off" if chat.reasoning_effort == "none" else chat.reasoning_effort
        try:
            ids = tokenizer.apply_chat_template(
                [m.model_dump(exclude_none=True) for m in chat.messages],
                add_generation_prompt=True,
                reasoning_effort=effort,
                tokenize=True,
                return_dict=False,
            )
        except (TemplateError, ValueError):
            return self.error(400, "Invalid chat messages")

        # Generate from the exact token sequence used to check the context.
        remaining = context - len(ids)
        limit = chat.max_completion_tokens or chat.max_tokens or remaining
        if not 0 < limit <= remaining:
            return self.error(400, f"Prompt and completion exceed {context} tokens")
        results = stream_generate(
            model,
            processor,
            prompt="",
            input_ids=mx.array([ids]),
            max_tokens=limit,
            temperature=chat.temperature,
            top_p=chat.top_p,
            top_k=chat.top_k,
        )
        try:
            self.completion(chat, results)
        except (ConnectionError, TimeoutError):
            pass
        except (RuntimeError, MemoryError, ValueError) as exc:
            print("MLX-VLM generation failed", type(exc).__name__, file=sys.stderr)
            if chat.stream:
                self.event({"error": {"message": "MLX-VLM generation failed"}})
            else:
                self.error(500, "MLX-VLM generation failed")
        finally:
            results.close()

    def event(self, data):
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())

    def completion(self, chat, results):
        base = {
            "id": "chatcmpl-" + secrets.token_hex(12),
            "object": "chat.completion.chunk" if chat.stream else "chat.completion",
            "created": int(time.time()),
            "model": name,
        }

        def chunk(delta, finish=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            self.event({**base, "choices": [choice]})

        if chat.stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk({"role": "assistant"})

        parts = {"reasoning_content": [], "content": []}

        def emit(field, text):
            if not text:
                return
            if chat.stream:
                chunk({field: text})
            else:
                parts[field].append(text)

        thinking = chat.reasoning_effort != "none"
        for result in results:
            # Cook closes this HTTP/1.0 connection when its client disconnects.
            if select.select([self.connection], [], [], 0)[0]:
                return
            # Qwen4's template opens the reasoning block. Its closing marker
            # is a single special token, including when streaming.
            text = result.text
            if thinking:
                before, end, text = text.partition("</think>")
                emit("reasoning_content", before)
                thinking = not end
            emit("content", text)

        usage = {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.generation_tokens,
            "total_tokens": result.total_tokens,
        }
        if chat.stream:
            chunk({}, result.finish_reason)
            if chat.stream_options and chat.stream_options.include_usage:
                self.event({**base, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = {"role": "assistant", "content": "".join(parts["content"])}
            if parts["reasoning_content"]:
                message["reasoning_content"] = "".join(parts["reasoning_content"])
            choice = {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
            self.respond(200, {**base, "choices": [choice], "usage": usage})


socket_path, snapshot, name, max_context = sys.argv[1:]
context = int(max_context)
bearer = ("Bearer " + os.environ.pop("COOK_ENGINE_KEY")).encode()
# Let Python release the tokenizer and multiprocessing resources on cook down.
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
print("Loading MLX-VLM")
model, processor = load(snapshot, trust_remote_code=False)
tokenizer = getattr(processor, "tokenizer", processor)
with UnixStreamServer(socket_path, Handler) as server:
    print("MLX-VLM ready")
    server.serve_forever()
