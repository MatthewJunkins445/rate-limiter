"""Deterministic stand-in for a chat model provider."""

from time import monotonic, sleep


class ProviderThrottle(Exception):
    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("Provider rate limit exceeded")
        self.retry_after = retry_after


class ProviderCancelled(Exception):
    """The caller cancelled generation."""


def generate(prompt: str, timeout_seconds: float, *, cancelled=None) -> str:
    if cancelled is not None and cancelled():
        raise ProviderCancelled("Generation cancelled")
    if timeout_seconds <= 0 or prompt == "simulate:timeout":
        raise TimeoutError("Provider deadline exceeded")
    if prompt == "simulate:throttle":
        raise ProviderThrottle(retry_after=1.0)
    if prompt == "simulate:error":
        raise RuntimeError("Provider failure")
    if prompt == "simulate:slow":
        start = monotonic()
        ready_at = start + 0.25
        deadline = start + timeout_seconds
        while True:
            if cancelled is not None and cancelled():
                raise ProviderCancelled("Generation cancelled")
            now = monotonic()
            if now >= deadline:
                raise TimeoutError("Provider deadline exceeded")
            if now >= ready_at:
                break
            sleep(min(0.02, ready_at - now, deadline - now))
    return f"Echo: {prompt}"
