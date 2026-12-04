import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil, isfinite
import secrets
from select import select
from socket import MSG_PEEK
from threading import Lock
from time import monotonic

from provider import ProviderCancelled, ProviderThrottle, generate


MAX_REPLAY_BYTES = 64 * 1024


@dataclass(frozen=True)
class Replay:
    prompt_digest: bytes
    body: bytes


@dataclass(frozen=True)
class Settings:
    requests_per_minute: float = 30
    burst: int = 5
    per_user_concurrency: int = 1
    shared_concurrency: int = 2
    duplicate_ttl_seconds: float = 60
    duplicate_capacity: int = 1024
    max_body_bytes: int = 8192
    provider_timeout_seconds: float = 10
    socket_timeout_seconds: float = 5
    default_cooldown_seconds: float = 1
    failure_threshold: int = 2

    def __post_init__(self):
        for value in vars(self).values():
            if not isfinite(value) or value <= 0:
                raise ValueError("settings must be finite and positive")
        for value in (self.burst, self.per_user_concurrency, self.shared_concurrency,
                      self.duplicate_capacity, self.max_body_bytes, self.failure_threshold):
            if type(value) is not int:
                raise ValueError("count settings must be integers")
        if self.requests_per_minute / 60 == 0:
            raise ValueError("requests_per_minute is too small")


class Admission:
    def __init__(self, settings, clock):
        self.settings = settings
        self.clock = clock
        self.lock = Lock()
        self.buckets = {}
        self.active = set()
        self.active_by_user = {}
        self.recent = OrderedDict()
        self.cooldown_until = float("-inf")
        self.consecutive_failures = 0

    def admit(self, user, request_id, prompt_digest):
        settings = self.settings
        key = (user, request_id)
        with self.lock:
            now = self.clock()
            while self.recent and next(iter(self.recent.values()))[0] <= now:
                self.recent.popitem(last=False)

            if key in self.active:
                return 409, "duplicate_request", None
            if key in self.recent:
                _, replay = self.recent[key]
                if replay is not None and replay.prompt_digest == prompt_digest:
                    return replay
                return 409, "duplicate_request", None
            if self.active_by_user.get(user, 0) >= settings.per_user_concurrency:
                return 429, "user_concurrency_limit", None

            refill = settings.requests_per_minute / 60
            tokens, updated_at = self.buckets.get(user, (settings.burst, now))
            tokens = min(settings.burst, tokens + (now - updated_at) * refill)
            if tokens < 1:
                return 429, "user_rate_limit", (1 - tokens) / refill

            if self.cooldown_until > now:
                return 503, "provider_cooldown", self.cooldown_until - now
            if len(self.active) >= settings.shared_concurrency:
                return 503, "shared_capacity", None
            if len(self.active) + len(self.recent) >= settings.duplicate_capacity:
                delay = next(iter(self.recent.values()))[0] - now if self.recent else None
                return 503, "history_capacity", delay

            self.buckets[user] = (tokens - 1, now)
            self.active.add(key)
            self.active_by_user[user] = self.active_by_user.get(user, 0) + 1
            return None

    def finish(self, user, request_id, cooldown=None, failed=False, replay=None):
        with self.lock:
            now = self.clock()
            if failed is not None:
                self.consecutive_failures = self.consecutive_failures + 1 if failed else 0
                if self.consecutive_failures >= self.settings.failure_threshold:
                    cooldown = self.settings.default_cooldown_seconds
                    self.consecutive_failures = 0
            if cooldown is not None:
                self.cooldown_until = max(self.cooldown_until, now + cooldown)
            key = (user, request_id)
            self.active.remove(key)
            self.active_by_user[user] -= 1
            self.recent[key] = (now + self.settings.duplicate_ttl_seconds, replay)


class ChatServer(ThreadingHTTPServer):
    def __init__(self, address, keys, settings=None, generate_fn=generate, clock=monotonic):
        self.keys = dict(keys)
        self.settings = settings or Settings()
        self.admission = Admission(self.settings, clock)
        self.generate = generate_fn
        super().__init__(address, ChatHandler)


class ChatHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(self.server.settings.socket_timeout_seconds)
        super().setup()

    def do_POST(self):
        if self.path != "/chat":
            self.send_error(404, "not_found")
            return
        scheme, _, key = self.headers.get("Authorization", "").partition(" ")
        user = self.server.keys.get(key) if scheme.lower() == "bearer" else None
        if user is None:
            self.send_error(401, "unauthorized")
            return

        request = self.read_chat()
        if request is None:
            return
        request_id, prompt = request

        prompt_digest = sha256(prompt.encode("utf-8")).digest()
        decision = self.server.admission.admit(user, request_id, prompt_digest)
        if isinstance(decision, Replay):
            self.send_body(200, decision.body)
            return
        if decision is not None:
            self.send_error(*decision)
            return

        cooldown = None
        failed = False
        replay = None
        try:
            response = self.server.generate(
                prompt, self.server.settings.provider_timeout_seconds,
                cancelled=self.client_disconnected,
            )
        except ProviderCancelled:
            failed = None
            self.close_connection = True
            return
        except ProviderThrottle as error:
            cooldown = error.retry_after
            if cooldown is None or not isfinite(cooldown) or cooldown <= 0:
                cooldown = self.server.settings.default_cooldown_seconds
            status, body = 503, {"error": "provider_cooldown"}
        except TimeoutError:
            failed = True
            status, body = 504, {"error": "provider_timeout"}
        except RuntimeError:
            failed = True
            status, body = 502, {"error": "provider_error"}
        else:
            status = 200
            response_body = json.dumps({"response": response}).encode("utf-8")
            # shortcut: larger responses retain duplicate protection only; add byte-budgeted storage if needed.
            if len(response_body) <= MAX_REPLAY_BYTES:
                replay = Replay(prompt_digest, response_body)
        finally:
            self.server.admission.finish(user, request_id, cooldown, failed, replay)
        if status == 200:
            self.send_body(200, response_body)
            return
        self.send_json(status, body, cooldown)

    def client_disconnected(self):
        connection = self.connection
        try:
            readable, _, _ = select([connection], [], [], 0)
            if not readable:
                return False
            timeout = connection.gettimeout()
            connection.setblocking(False)
            try:
                # EOF also covers clients that half-close the request side.
                return connection.recv(1, MSG_PEEK) == b""
            finally:
                connection.settimeout(timeout)
        except BlockingIOError:
            return False
        except ConnectionError:
            return True

    def read_chat(self):
        if self.headers.get("Transfer-Encoding") is not None:
            self.send_error(400, "invalid_content_length")
            return None
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            self.send_error(411, "content_length_required")
            return None
        length = lengths[0]
        if len(lengths) != 1 or not length.isascii() or not length.isdecimal():
            self.send_error(400, "invalid_content_length")
            return None
        length = length.lstrip("0") or "0"
        limit = self.server.settings.max_body_bytes
        if len(length) > len(str(limit)) or int(length) > limit:
            self.send_error(413, "payload_too_large")
            return None
        if self.headers.get_content_type() != "application/json":
            self.send_error(415, "unsupported_media_type")
            return None
        try:
            payload = self.rfile.read(int(length))
            if len(payload) != int(length):
                self.send_error(400, "incomplete_body")
                return None
            data = json.loads(payload.decode("utf-8"))
        except TimeoutError:
            self.send_error(408, "request_timeout")
            return None
        except (ValueError, RecursionError):
            self.send_error(400, "invalid_json")
            return None
        if isinstance(data, dict):
            request_id = data.get("request_id")
            prompt = data.get("prompt")
            if isinstance(request_id, str) and request_id.strip() and len(request_id) <= 128:
                if isinstance(prompt, str) and prompt.strip():
                    if not any(0xD800 <= ord(char) <= 0xDFFF for char in prompt + request_id):
                        return request_id, prompt
        self.send_error(400, "invalid_request")
        return None

    def send_error(self, code, message=None, explain=None):
        retry_after = explain if isinstance(explain, (int, float)) else None
        self.send_json(code, {"error": message or "invalid_http_request"}, retry_after)

    def send_json(self, code, payload, retry_after=None):
        self.send_body(code, json.dumps(payload).encode("utf-8"), retry_after)

    def send_body(self, code, body, retry_after=None):
        self.close_connection = True
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if code == 401:
                self.send_header("WWW-Authenticate", "Bearer")
            if retry_after is not None:
                self.send_header("Retry-After", str(max(1, ceil(retry_after))))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Run the local chat rate limiter.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ollama-model", help="Use this installed local Ollama model instead of the simulator.")
    args = parser.parse_args()

    settings = Settings()
    generate_fn = generate
    if args.ollama_model:
        from ollama_provider import OllamaProvider

        settings = Settings(provider_timeout_seconds=60)
        generate_fn = OllamaProvider(args.ollama_model)

    keys = {secrets.token_urlsafe(24): user for user in ("alice", "bob")}
    with ChatServer(("127.0.0.1", args.port), keys, settings=settings, generate_fn=generate_fn) as server:
        print(f"Listening on http://127.0.0.1:{server.server_port}/chat", flush=True)
        for key, user in keys.items():
            print(f"{user} bearer key: {key}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
