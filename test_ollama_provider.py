from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import patch

from ollama_provider import OllamaProvider, _MAX_RESPONSE_BYTES
from provider import ProviderCancelled, ProviderThrottle


class OllamaProviderTests(unittest.TestCase):
    @patch("ollama_provider.HTTPConnection")
    def test_returns_text_and_usage_from_bounded_local_request(self, connection_type):
        connection = connection_type.return_value
        response = connection.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.length = 0
        response.read.return_value = (
            b'{"done":true,"message":{"content":"hello"},"prompt_eval_count":7,"eval_count":2}'
        )

        result = OllamaProvider("local-model").generate_with_usage("hi", 10)

        self.assertEqual((result.text, result.prompt_tokens, result.completion_tokens), ("hello", 7, 2))
        self.assertEqual(connection_type.call_args.args, ("127.0.0.1", 11434))
        self.assertGreater(connection_type.call_args.kwargs["timeout"], 0)
        self.assertLessEqual(connection_type.call_args.kwargs["timeout"], 10)
        method, path, payload, _headers = connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/chat"))
        request = json.loads(payload)
        self.assertFalse(request["stream"])
        self.assertEqual(request["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(request["options"], {"num_ctx": 4096, "num_predict": 128})
        response.read.assert_called_once_with(_MAX_RESPONSE_BYTES + 1)
        connection.close.assert_called_once()

    @patch("ollama_provider.HTTPConnection")
    def test_overload_uses_retry_after_without_reading_body(self, connection_type):
        response = connection_type.return_value.getresponse.return_value.__enter__.return_value
        for status in (429, 503):
            with self.subTest(status=status):
                response.status = status
                response.getheader.return_value = "8"
                cancellation_checks = iter([False, True])
                with self.assertRaises(ProviderThrottle) as raised:
                    OllamaProvider("local-model")(
                        "hi", 10, cancelled=lambda: next(cancellation_checks)
                    )
                self.assertEqual(raised.exception.retry_after, 8.0)
        response.read.assert_not_called()

    @patch("ollama_provider.HTTPConnection")
    def test_timeout_and_cancellation_precedence(self, connection_type):
        connection = connection_type.return_value
        connection.getresponse.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            OllamaProvider("local-model")("hi", 10)
        cancellation_checks = iter([False, True])
        connection.getresponse.side_effect = None
        response = connection.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.length = 0
        response.read.return_value = b'{"done":true,"message":{"content":"hello"}}'
        with self.assertRaises(ProviderCancelled):
            OllamaProvider("local-model")("hi", 10, cancelled=lambda: next(cancellation_checks))
        connection_type.reset_mock()
        with self.assertRaises(ProviderCancelled):
            OllamaProvider("local-model")("hi", 10, cancelled=lambda: True)
        connection_type.assert_not_called()

    @patch("ollama_provider.HTTPConnection")
    def test_status_received_after_deadline_is_a_timeout(self, connection_type):
        response = connection_type.return_value.getresponse.return_value.__enter__.return_value
        for status in (429, 500, 503):
            with self.subTest(status=status):
                response.status = status
                with patch("ollama_provider.monotonic", side_effect=[0, 0, 0, 11]):
                    with self.assertRaises(TimeoutError):
                        OllamaProvider("local-model")("hi", 10)
        response.read.assert_not_called()

    def test_slow_headers_and_body_cannot_extend_total_deadline(self):
        for slow_headers in (True, False):
            with self.subTest(slow_headers=slow_headers):
                self.check_slow_response_deadline(slow_headers)

    def check_slow_response_deadline(self, slow_headers):
        stop = Event()
        started = Event()

        class SlowHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                if not slow_headers:
                    self.wfile.write(b"Content-Length: 100\r\n\r\n")
                started.set()
                try:
                    for _ in range(100):
                        if stop.wait(0.02):
                            break
                        self.wfile.write(b"x")
                except OSError:
                    pass

        with HTTPServer(("127.0.0.1", 0), SlowHandler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                with patch(
                    "ollama_provider.HTTPConnection",
                    side_effect=lambda host, port, **kwargs: HTTPConnection(
                        host, server.server_port, **kwargs
                    ),
                ):
                    begin = monotonic()
                    with self.assertRaises(TimeoutError):
                        OllamaProvider("local-model")("hi", 0.15)
                    elapsed = monotonic() - begin
                self.assertTrue(started.is_set())
                self.assertLess(elapsed, 0.75)
            finally:
                stop.set()
                server.shutdown()
                thread.join(2)

    @patch("ollama_provider.HTTPConnection")
    def test_rejects_oversized_and_incomplete_response(self, connection_type):
        response = connection_type.return_value.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.length = 0
        for body in (b" " * (_MAX_RESPONSE_BYTES + 1), b'{"done":false}', b"not JSON"):
            with self.subTest(body_length=len(body)):
                response.read.return_value = body
                with self.assertRaises(RuntimeError):
                    OllamaProvider("local-model")("hi", 10)
