"""Run a repeatable two-user load demo against the local chat API."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from statistics import median
from threading import Event, Lock, Thread
from time import monotonic, sleep

from app import ChatServer, Settings
from provider import generate


class Demo:
    def __init__(self, settings):
        self.settings = settings
        self.calls = 0
        self.lock = Lock()
        self.alice_started = Event()
        self.release_alice = Event()

    def provider(self, prompt, timeout, *, cancelled):
        with self.lock:
            self.calls += 1
        if prompt == "hold Alice's first generation":
            self.alice_started.set()
            if not self.release_alice.wait(timeout):
                raise TimeoutError
        return generate(prompt, timeout, cancelled=cancelled)

    @contextmanager
    def serve(self):
        with ChatServer(
            ("127.0.0.1", 0),
            {"alice-demo": "Alice", "bob-demo": "Bob"},
            settings=self.settings,
            generate_fn=self.provider,
        ) as server:
            self.port = server.server_port
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                yield
            finally:
                self.release_alice.set()
                server.shutdown()
                thread.join()

    def chat(self, user, request_id, prompt="Hello"):
        started = monotonic()
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "POST", "/chat", json.dumps({"request_id": request_id, "prompt": prompt}),
                {"Authorization": f"Bearer {user}-demo", "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = json.loads(response.read())
            label = f"{response.status} {body.get('error', 'ok')}"
            return label, (monotonic() - started) * 1000, response.getheader("Retry-After")
        finally:
            connection.close()


def summarize_calls(demo, responses):
    print("  Responses")
    for label, count in sorted(Counter(label for label, _, _ in responses).items()):
        print(f"    {label}: {count}")
    print(f"  Provider calls: {demo.calls}")
    avoided = len(responses) - demo.calls
    print(f"  Requests that never reached the provider: {avoided}/{len(responses)} HTTP submissions")


def fairness_demo():
    print("Fairness while Alice floods the API")
    demo = Demo(Settings(burst=5, requests_per_minute=1))
    repeated_prompt = "hold Alice's first generation"
    alice_flood = []
    bob_probes = []

    with demo.serve(), ThreadPoolExecutor(max_workers=8) as pool:
        first = pool.submit(demo.chat, "alice", "repeat", repeated_prompt)
        try:
            if not demo.alice_started.wait(3):
                raise RuntimeError("Alice's first generation did not start")
            for wave in range(4):
                pending = [
                    pool.submit(demo.chat, "alice", "repeat", repeated_prompt) for _ in range(6)
                ]
                pending += [
                    pool.submit(demo.chat, "alice", f"job-{wave}-{job}") for job in range(6)
                ]
                bob_probes.append(demo.chat("bob", f"probe-{wave}"))
                alice_flood.extend(future.result() for future in pending)
        finally:
            demo.release_alice.set()
        first_result = first.result()
        alice_rate_test = [demo.chat("alice", f"rate-{index}") for index in range(8)]

    summarize_calls(demo, [first_result, *alice_flood, *bob_probes, *alice_rate_test])
    successes = [latency for label, latency, _ in bob_probes if label == "200 ok"]
    print(f"  Bob successes during the flood: {len(successes)}/{len(bob_probes)}")
    if successes:
        print(f"  Bob successful probe latency: median {median(successes):.1f} ms, max {max(successes):.1f} ms")
    assert len(successes) == 4
    assert demo.calls == 9
    assert Counter(label for label, _, _ in alice_flood) == {
        "409 duplicate_request": 24, "429 user_concurrency_limit": 24,
    }
    assert Counter(label for label, _, _ in alice_rate_test) == {
        "200 ok": 4, "429 user_rate_limit": 4,
    }


def cooldown_demo():
    print()
    print("Shared cooldown caused by Alice's failing jobs, then by an explicit throttle")
    demo = Demo(Settings(default_cooldown_seconds=0.25, burst=8, requests_per_minute=1200))
    responses = []
    with demo.serve():
        for name, triggers in (
            ("consecutive failures", (
                ("simulate:timeout", "504 provider_timeout"),
                ("simulate:error", "502 provider_error"),
            )),
            ("explicit provider throttle", (("simulate:throttle", "503 provider_cooldown"),)),
        ):
            for index, (prompt, expected) in enumerate(triggers):
                trigger = demo.chat("alice", f"{name}-trigger-{index}", prompt)
                responses.append(trigger)
                assert trigger[0] == expected
            started = monotonic()
            label, latency, retry_after = demo.chat("bob", f"{name}-probe")
            responses.append((label, latency, retry_after))
            assert label == "503 provider_cooldown"
            bob_blocked = 1
            while monotonic() - started < 3:
                sleep(0.02)
                result = demo.chat("bob", f"{name}-probe")
                responses.append(result)
                if result[0] == "200 ok":
                    elapsed = monotonic() - started
                    print(
                        f"  {name}: Bob blocked {bob_blocked} times, "
                        f"first Retry-After {retry_after}s, first success after {elapsed:.3f}s"
                    )
                    break
                assert result[0] == "503 provider_cooldown"
                bob_blocked += 1
            else:
                raise RuntimeError(f"no successful probe after {name}")
    summarize_calls(demo, responses)
    assert demo.calls == 5


if __name__ == "__main__":
    fairness_demo()
    cooldown_demo()
