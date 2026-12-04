import json
import unittest
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.client import HTTPConnection
from socket import SHUT_RDWR
from threading import Barrier, Event, Thread, current_thread
from time import monotonic

from app import ChatServer, MAX_REPLAY_BYTES, Settings
from provider import ProviderCancelled, ProviderThrottle


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.calls = []

    def start_server(self, generator=None, **settings):
        def generate(prompt, timeout, *, cancelled=None):
            self.calls.append(prompt)
            return generator(prompt, timeout, cancelled=cancelled) if generator else "response"

        server = ChatServer(
            ("127.0.0.1", 0),
            {"key-a": "UserA", "key-b": "userB", "key-c": "userC"},
            settings=Settings(**settings),
            generate_fn=generate,
            clock=lambda: self.now,
        )
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def chat(self, request_id="a", prompt="hello", *, key="key-a", raw=None):
        body = json.dumps({"request_id": request_id, "prompt": prompt}) if raw is None else raw
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "POST", "/chat", body,
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            return response.status, response.getheader("Retry-After"), json.loads(response.read())
        finally:
            connection.close()

    def test_invalid_auth_and_body_do_not_call_provider(self):
        self.start_server(max_body_bytes=128)
        self.assertEqual(self.chat(key="unknown")[0], 401)
        self.assertEqual(self.chat(prompt="x" * 129)[0], 413)
        for raw in ("{", "[]", '{"request_id":true,"prompt":"hello"}', '{"request_id":"a","prompt":""}'):
            with self.subTest(raw=raw):
                self.assertEqual(self.chat(raw=raw)[0], 400)
        self.assertEqual(self.calls, [])

    def test_refill_and_user_isolation(self):
        self.start_server(burst=2, requests_per_minute=30)
        self.assertEqual(self.chat("first")[0], 200)
        self.assertEqual(self.chat("second")[0], 200)
        self.assertEqual(self.chat("next")[:2], (429, "2"))
        self.assertEqual(self.chat("first", key="key-b")[0], 200)
        self.assertEqual(len(self.calls), 3)
        self.now += 2
        self.assertEqual(self.chat("next")[0], 200)
        self.assertEqual(len(self.calls), 4)

    def test_in_flight_duplicate_and_capacity(self):
        started = Event()
        second_started = Event()
        release = Event()

        def generate(prompt, _timeout, *, cancelled):
            if prompt in {"first", "second"}:
                (started if prompt == "first" else second_started).set()
                if not release.wait(5):
                    raise AssertionError("test did not release provider")
            return "response"

        self.start_server(generate, per_user_concurrency=1, shared_concurrency=2)
        saved = self.chat("cached")
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat, "same", "first")
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.chat("same"), (409, None, {"error": "duplicate_request"}))
                self.assertEqual(self.chat("new"), (429, None, {"error": "user_concurrency_limit"}))
                second = pool.submit(self.chat, "same", "second", key="key-b")
                self.assertTrue(second_started.wait(5))
                self.assertEqual(self.chat(key="key-c"), (503, None, {"error": "shared_capacity"}))
                self.assertEqual(self.chat("cached"), saved)
                self.assertCountEqual(self.calls, ["hello", "first", "second"])
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5)[0], 200)
            self.assertEqual(second.result(timeout=5)[0], 200)
        self.assertEqual(self.chat("same")[0], 409)
        self.assertEqual(self.chat("same", "first"), (200, None, {"response": "response"}))
        self.assertEqual(self.chat(key="key-c")[0], 200)
        self.assertEqual(len(self.calls), 4)

    def test_simultaneous_duplicates_admit_one_provider_call(self):
        barrier = Barrier(2, timeout=5)
        release = Event()

        def submit():
            barrier.wait()
            return self.chat("same")[0]

        def generate(_prompt, _timeout, *, cancelled):
            if not release.wait(5):
                raise AssertionError("test did not release provider")
            return "response"

        self.start_server(generate)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(submit), pool.submit(submit)}
            try:
                done, pending = wait(futures, timeout=4, return_when=FIRST_COMPLETED)
                self.assertEqual(len(done), 1)
                self.assertEqual(done.pop().result(), 409)
                self.assertEqual(self.calls, ["hello"])
            finally:
                release.set()
            self.assertEqual(pending.pop().result(timeout=5), 200)
        self.assertEqual(self.calls, ["hello"])
        self.assertEqual(self.chat("same")[0], 200)
        self.assertEqual(self.calls, ["hello"])

    def test_disconnect_cancels_generation_and_releases_user_slot(self):
        started = Event()
        cancelled_generation = Event()
        handler_threads = []

        def generate(prompt, timeout, *, cancelled):
            if prompt == "disconnect":
                handler_threads.append(current_thread())
                started.set()
                deadline = monotonic() + timeout
                while monotonic() < deadline:
                    if cancelled():
                        cancelled_generation.set()
                        raise ProviderCancelled
                    cancelled_generation.wait(0.01)
                raise TimeoutError
            return "response"

        self.start_server(generate, per_user_concurrency=1, provider_timeout_seconds=3)
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(
                "POST", "/chat", json.dumps({"request_id": "first", "prompt": "disconnect"}),
                {"Authorization": "Bearer key-a", "Content-Type": "application/json"},
            )
            self.assertTrue(started.wait(5))
            self.assertEqual(self.chat("next")[0], 429)
            connection.sock.shutdown(SHUT_RDWR)
        finally:
            connection.close()

        self.assertTrue(cancelled_generation.wait(2))
        handler_threads[0].join(2)
        self.assertFalse(handler_threads[0].is_alive())
        self.assertEqual(self.chat("first", "disconnect")[0], 409)
        self.assertEqual(self.chat("next")[0], 200)
        self.assertEqual(self.calls, ["disconnect", "hello"])

    def test_provider_throttle_blocks_both_users_until_retry_after(self):
        def generate(prompt, _timeout, *, cancelled):
            if prompt == "throttle":
                raise ProviderThrottle(2.5)
            return "response"

        self.start_server(generate)
        saved = self.chat("cached", key="key-b")
        self.assertEqual(self.chat("first", "throttle")[:2], (503, "3"))
        self.assertEqual(self.chat("cached", key="key-b"), saved)
        self.assertEqual(self.chat("first", "throttle")[0], 409)
        self.assertEqual(self.chat("second", key="key-b")[:2], (503, "3"))
        self.assertEqual(self.calls, ["hello", "throttle"])
        self.now += 2.5
        self.assertEqual(self.chat("second", key="key-b")[0], 200)
        self.assertEqual(len(self.calls), 3)

    def test_timeouts_and_errors_trigger_cooldown_and_release_slots(self):
        def generate(prompt, _timeout, *, cancelled):
            if prompt == "timeout":
                raise TimeoutError
            if prompt == "error":
                raise RuntimeError
            return "response"

        self.start_server(generate, failure_threshold=2, default_cooldown_seconds=4)
        self.assertEqual(self.chat("first", "timeout")[0], 504)
        self.assertEqual(self.chat("first", "timeout")[0], 409)
        self.assertEqual(self.chat("second", "error")[0], 502)
        self.assertEqual(self.chat("third")[:2], (503, "4"))
        self.assertEqual(self.calls, ["timeout", "error"])
        self.now += 4
        self.assertEqual(self.chat("third")[0], 200)
        self.assertEqual(len(self.calls), 3)

    def test_duplicate_history_remains_bounded_without_evicting_live_ids(self):
        self.start_server(duplicate_capacity=1, duplicate_ttl_seconds=5)
        self.assertEqual(self.chat("first")[0], 200)
        self.assertEqual(self.chat("second")[0], 503)
        self.assertEqual(self.chat("first")[0], 200)
        self.assertEqual(self.chat("first", "changed")[0], 409)
        self.assertEqual(len(self.calls), 1)
        self.now += 4
        self.assertEqual(self.chat("first")[0], 200)
        self.now += 1
        self.assertEqual(self.chat("first", "changed")[0], 200)
        self.assertEqual(len(self.calls), 2)

    def test_replay_uses_exact_prompt_and_caller_and_skips_rate_limit(self):
        self.start_server(lambda prompt, timeout, cancelled: f"response to {prompt}", burst=1)
        saved = self.chat("same", "héllo")
        self.assertEqual(self.chat("other")[0], 429)
        self.assertEqual(self.chat("same", "héllo"), saved)
        self.assertEqual(self.chat("same", "héllo ")[0], 409)
        self.assertEqual(self.chat("same", "world", key="key-b"), (
            200, None, {"response": "response to world"},
        ))
        self.assertEqual(self.calls, ["héllo", "world"])

    def test_oversize_response_is_returned_but_not_cached(self):
        output = "x" * MAX_REPLAY_BYTES
        self.start_server(lambda prompt, timeout, cancelled: output)
        self.assertEqual(self.chat()[2], {"response": output})
        self.assertEqual(self.chat()[0], 409)
        self.assertEqual(self.calls, ["hello"])

    def test_restart_resets_state(self):
        self.start_server(burst=1)
        self.assertEqual(self.chat("same")[0], 200)
        self.assertEqual(self.chat("same")[0], 200)
        self.assertEqual(self.chat("fresh")[0], 429)
        self.start_server(burst=1)
        self.assertEqual(self.chat("same")[0], 200)
        self.assertEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
