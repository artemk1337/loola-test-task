import io
import json
import unittest
from email.utils import formatdate
from http.client import IncompleteRead
from unittest.mock import patch
from urllib.error import HTTPError

from loola.client import ChatClient, ClientError, ContextLengthExceeded


def response_for(value):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(value).encode()

    return Response()


class ChatClientTests(unittest.TestCase):
    def setUp(self):
        self.sleeps = []
        self.client = ChatClient("https://example.test/v1/", "secret", "model-x", sleep=self.sleeps.append)

    @patch("loola.client.urlopen")
    def test_sends_payload_and_normalizes_tool_call(self, urlopen):
        call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":1}"}}
        urlopen.return_value = response_for({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]})

        result = self.client.complete([{"role": "user", "content": "hi"}], [{"type": "function"}], max_tokens=90)

        self.assertEqual(result, {"role": "assistant", "content": None, "tool_calls": [call]})
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertEqual(payload["temperature"], 0.1)
        self.assertEqual(payload["max_tokens"], 90)

    @patch("loola.client.urlopen")
    def test_retries_transient_then_succeeds(self, urlopen):
        urlopen.side_effect = [HTTPError("https://example.test", 503, "busy", {}, io.BytesIO()), response_for({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})]

        result = self.client.complete([], None, max_tokens=10)

        self.assertEqual(result, {"role": "assistant", "content": "ok"})
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.sleeps, [0.5])

    @patch("loola.client.urlopen")
    def test_retries_incomplete_read_then_succeeds_and_closes_response(self, urlopen):
        class InterruptedResponse:
            closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def read(self):
                raise IncompleteRead(b'{"choices":')

        interrupted = InterruptedResponse()
        urlopen.side_effect = [interrupted, response_for({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})]

        result = self.client.complete([], None, max_tokens=10)

        self.assertEqual(result, {"role": "assistant", "content": "ok"})
        self.assertTrue(interrupted.closed)
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.sleeps, [0.5])

    @patch("loola.client.urlopen")
    def test_incomplete_read_exhaustion_is_terminal(self, urlopen):
        client = ChatClient("https://example.test/v1", "secret", "model-x", attempts=2, sleep=self.sleeps.append)
        urlopen.side_effect = IncompleteRead(b"partial")

        with self.assertRaisesRegex(ClientError, "after 2 attempts"):
            client.complete([], None, max_tokens=10)

        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(self.sleeps, [0.5])

    @patch("loola.client.urlopen")
    def test_incomplete_read_retry_budget_exhaustion_is_terminal(self, urlopen):
        client = ChatClient("https://example.test/v1", "secret", "model-x", max_retry_wait=0, sleep=self.sleeps.append)
        urlopen.side_effect = IncompleteRead(b"partial")

        with self.assertRaisesRegex(ClientError, "budget"):
            client.complete([], None, max_tokens=10)

        urlopen.assert_called_once()
        self.assertEqual(self.sleeps, [])

    @patch("loola.client.urlopen")
    def test_transient_exhaustion_is_terminal(self, urlopen):
        bodies = [io.BytesIO() for _ in range(3)]
        urlopen.side_effect = [HTTPError("https://example.test", 429, "busy", {}, body) for body in bodies]
        with self.assertRaises(ClientError):
            self.client.complete([], None, max_tokens=10)
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(self.sleeps, [0.5, 1.0])
        self.assertTrue(all(body.closed for body in bodies))

    @patch("loola.client.urlopen")
    def test_auth_error_is_not_retried(self, urlopen):
        urlopen.side_effect = HTTPError("https://example.test", 401, "denied", {}, io.BytesIO())
        with self.assertRaises(ClientError):
            self.client.complete([], None, max_tokens=10)
        urlopen.assert_called_once()
        self.assertEqual(self.sleeps, [])

    @patch("loola.client.urlopen")
    def test_context_length_structured_error_has_specific_exception(self, urlopen):
        body = io.BytesIO(b'{"error":{"code":"context_length_exceeded"}}')
        urlopen.side_effect = HTTPError("https://example.test", 400, "bad", {}, body)
        with self.assertRaises(ContextLengthExceeded):
            self.client.complete([], None, max_tokens=10)
        self.assertTrue(body.closed)
        urlopen.assert_called_once()

    @patch("loola.client.urlopen")
    def test_ordinary_bad_request_stays_terminal_without_body_leak(self, urlopen):
        urlopen.side_effect = HTTPError("https://example.test", 400, "bad", {}, io.BytesIO(b"secret response"))
        with self.assertRaisesRegex(ClientError, "HTTP 400") as caught:
            self.client.complete([], None, max_tokens=10)
        self.assertNotIn("secret", str(caught.exception))
        urlopen.assert_called_once()

    @patch("loola.client.urlopen")
    def test_retry_after_numeric_is_honored(self, urlopen):
        urlopen.side_effect = [HTTPError("https://example.test", 429, "busy", {"Retry-After": "3.25"}, io.BytesIO()), response_for({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})]
        self.client.complete([], None, max_tokens=10)
        self.assertEqual(self.sleeps, [3.25])

    @patch("loola.client.time.time", return_value=1000)
    @patch("loola.client.urlopen")
    def test_retry_after_http_date_is_honored(self, urlopen, _now):
        urlopen.side_effect = [HTTPError("https://example.test", 429, "busy", {"Retry-After": formatdate(1007, usegmt=True)}, io.BytesIO()), response_for({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})]
        self.client.complete([], None, max_tokens=10)
        self.assertEqual(self.sleeps, [7.0])

    @patch("loola.client.urlopen")
    def test_invalid_retry_after_uses_backoff_and_budget_exhaustion_fails(self, urlopen):
        urlopen.side_effect = [HTTPError("https://example.test", 429, "busy", {"Retry-After": "nan"}, io.BytesIO()), response_for({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})]
        self.client.complete([], None, max_tokens=10)
        self.assertEqual(self.sleeps, [0.5])

        self.sleeps.clear()
        client = ChatClient("https://example.test/v1", "secret", "model-x", attempts=3, max_retry_wait=1, sleep=self.sleeps.append)
        urlopen.side_effect = [HTTPError("https://example.test", 429, "busy", {"Retry-After": "1"}, io.BytesIO()), HTTPError("https://example.test", 429, "busy", {"Retry-After": "0.5"}, io.BytesIO())]
        with self.assertRaisesRegex(ClientError, "budget"):
            client.complete([], None, max_tokens=10)
        self.assertEqual(self.sleeps, [1.0])

    @patch("loola.client.urlopen")
    def test_malformed_response_is_not_retried(self, urlopen):
        class InvalidResponse(response_for({}).__class__):
            def read(self):
                return b"not json"

        urlopen.return_value = InvalidResponse()
        with self.assertRaises(ClientError):
            self.client.complete([], None, max_tokens=10)
        urlopen.assert_called_once()

    @patch("loola.client.urlopen")
    def test_sends_summary_request_without_tools_or_empty_authorization(self, urlopen):
        urlopen.return_value = response_for({"choices": [{"message": {"role": "assistant", "content": "summary"}}]})
        client = ChatClient("http://localhost:8080/v1", "", "local")
        client.complete([{"role": "user", "content": "summarize"}], [], max_tokens=10)

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)
        self.assertIsNone(request.get_header("Authorization"))

    @patch("loola.client.urlopen")
    def test_truncated_response_is_not_treated_as_a_final_answer(self, urlopen):
        urlopen.return_value = response_for({"choices": [{
            "finish_reason": "length", "message": {"role": "assistant", "content": "unfinished"},
        }]})

        with self.assertRaisesRegex(ClientError, "length"):
            self.client.complete([], [], max_tokens=10)
        urlopen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
