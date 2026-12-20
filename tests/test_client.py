import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from loola.client import ChatClient, ClientError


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
    def test_transient_exhaustion_is_terminal(self, urlopen):
        urlopen.side_effect = HTTPError("https://example.test", 429, "busy", {}, io.BytesIO())
        with self.assertRaises(ClientError):
            self.client.complete([], None, max_tokens=10)
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(self.sleeps, [0.5, 1.0])

    @patch("loola.client.urlopen")
    def test_auth_error_is_not_retried(self, urlopen):
        urlopen.side_effect = HTTPError("https://example.test", 401, "denied", {}, io.BytesIO())
        with self.assertRaises(ClientError):
            self.client.complete([], None, max_tokens=10)
        urlopen.assert_called_once()
        self.assertEqual(self.sleeps, [])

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
