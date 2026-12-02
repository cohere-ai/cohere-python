import unittest

import httpx

import cohere


class RequestSent(Exception):
    pass


def _raise_request_sent(request: httpx.Request) -> httpx.Response:
    raise RequestSent()


class TestExperimentalKwargWarning(unittest.TestCase):
    def test_response_format_none_reaches_request(self) -> None:
        co = cohere.ClientV2(api_key="n/a", httpx_client=httpx.Client(transport=httpx.MockTransport(_raise_request_sent)))
        with self.assertRaises(RequestSent):
            co.chat(model="command-a-03-2025", messages=[{"role": "user", "content": "hi"}], response_format=None)
