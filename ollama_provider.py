"""Non-streaming adapter for an Ollama daemon on the local machine."""

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPConnection, HTTPException
import json
from socket import SHUT_RDWR
from threading import Timer
from time import monotonic

from provider import ProviderCancelled, ProviderThrottle


_MAX_RESPONSE_BYTES = 64 * 1024


@dataclass(frozen=True)
class OllamaResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class OllamaProvider:
    """Use a locally installed model selected by the server operator."""

    def __init__(self, model: str) -> None:
        self.model = model

    def __call__(self, prompt: str, timeout_seconds: float, *, cancelled=None) -> str:
        return self.generate_with_usage(prompt, timeout_seconds, cancelled=cancelled).text

    def generate_with_usage(
        self, prompt: str, timeout_seconds: float, *, cancelled=None
    ) -> OllamaResult:
        if cancelled is not None and cancelled():
            raise ProviderCancelled("Generation cancelled")
        if timeout_seconds <= 0:
            raise TimeoutError("Ollama deadline exceeded")

        deadline = monotonic() + timeout_seconds
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_ctx": 4096, "num_predict": 128},
        }).encode("utf-8")
        connection = HTTPConnection("127.0.0.1", 11434, timeout=_remaining(deadline))
        watchdog = None
        try:
            connection.connect()
            # HTTPResponse can take ownership of the socket for a closing response.
            watchdog = Timer(_remaining(deadline), _interrupt, args=(connection.sock,))
            watchdog.start()
            connection.request("POST", "/api/chat", payload, {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                _remaining(deadline)
                if response.status in (429, 503):
                    raise ProviderThrottle(_retry_after(response.getheader("Retry-After")))
                if response.status != 200:
                    raise RuntimeError(f"Ollama returned HTTP {response.status}")
                body = response.read(_MAX_RESPONSE_BYTES + 1)
                _remaining(deadline)
                if len(body) > _MAX_RESPONSE_BYTES or response.length:
                    raise RuntimeError("Invalid Ollama response size")
        except TimeoutError:
            raise
        except (HTTPException, OSError) as error:
            _remaining(deadline)
            raise RuntimeError("Ollama request failed") from error
        finally:
            if watchdog is not None:
                watchdog.cancel()
                watchdog.join()
            connection.close()

        result = _parse_result(body)
        _remaining(deadline)
        if cancelled is not None and cancelled():
            raise ProviderCancelled("Generation cancelled")
        return result


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Ollama deadline exceeded")
    return remaining


def _interrupt(connection_socket) -> None:
    try:
        connection_socket.shutdown(SHUT_RDWR)
    except OSError:
        pass


def _parse_result(body: bytes) -> OllamaResult:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise RuntimeError("Ollama returned invalid JSON") from error
    if not isinstance(data, dict) or data.get("done") is not True or "error" in data:
        raise RuntimeError("Ollama returned an incomplete chat response")
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise RuntimeError("Ollama response is missing assistant content")
    return OllamaResult(
        content, _token_count(data.get("prompt_eval_count")), _token_count(data.get("eval_count"))
    )


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        if value.isascii() and value.isdecimal():
            return float(int(value))
        date = parsedate_to_datetime(value)
        return (date - datetime.now(timezone.utc)).total_seconds()
    except (ValueError, TypeError, OverflowError):
        return None
