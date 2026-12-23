import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from mini_agent.llm import LLMError, OpenAICompatibleModel


@pytest.fixture
def serve():
    servers = []

    def start(responses):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                status, body = responses[len(seen) - 1]
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return OpenAICompatibleModel(f"http://127.0.0.1:{server.server_port}/v1/", "m", "k", backoff=0), seen

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def ok(message):
    return 200, {"choices": [{"message": message}]}


def test_parses_tool_calls_and_round_trips(serve):
    calls = [{"id": "1", "type": "function", "function": {"name": "t", "arguments": '{"a":"b"}'}}]
    model, seen = serve([ok({"content": None, "tool_calls": calls, "reasoning_content": "想"})])
    reply = model.complete([{"role": "user", "content": "hi"}], [])
    assert reply.to_message() == {"role": "assistant", "content": "", "tool_calls": calls, "reasoning_content": "想"}
    assert seen[0][0] == "/v1/chat/completions" and "tools" not in seen[0][1]


def test_retries_overload(serve):
    model, seen = serve([(503, {}), (429, {}), ok({"content": "好"})])
    assert model.complete([], []).text == "好" and len(seen) == 3


def test_does_not_retry_bad_key(serve):
    model, seen = serve([(401, {"error": "bad key"})])
    with pytest.raises(LLMError, match="401"):
        model.complete([], [])
    assert len(seen) == 1


@pytest.mark.parametrize("body", [b"<html>", {}, {"choices": []}, []])
def test_malformed_response(serve, body):
    model, _ = serve([(200, body)])
    with pytest.raises(LLMError):
        model.complete([], [])
