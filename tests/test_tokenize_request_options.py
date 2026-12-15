import asyncio
import copy
import typing
import unittest
from unittest import mock

import httpx

import cohere

WARNING = "sdk-api-warning-message"


def _make_handler(
    seen: typing.List[httpx.Request], body: typing.Dict[str, typing.Any]
) -> typing.Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    return handler


def _fail(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
    raise RuntimeError("offline tokenizer unavailable")


async def _afail(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
    raise RuntimeError("offline tokenizer unavailable")


TOKENIZE_BODY = {"tokens": [1], "token_strings": ["a"]}
DETOKENIZE_BODY = {"text": "a"}

CASES: typing.List[typing.Tuple[str, typing.Any, typing.Dict[str, str]]] = [
    ("empty", {}, {}),
    ("none_headers", {"additional_headers": None}, {}),
    ("custom_headers", {"additional_headers": {"X-Custom": "1"}}, {"x-custom": "1"}),
]


class TestTokenizeRequestOptionsNotMutated(unittest.TestCase):
    def _check(self, call: typing.Callable[[typing.Any], typing.Any], seen: typing.List[httpx.Request]) -> None:
        for name, opts, expected in CASES:
            with self.subTest(name):
                seen.clear()
                original = copy.deepcopy(opts)
                call(opts)
                self.assertEqual(opts, original)
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0].headers[WARNING], "offline_tokenizer_failed")
                for k, v in expected.items():
                    self.assertEqual(seen[0].headers[k], v)

    def _sync_client(
        self, body: typing.Dict[str, typing.Any]
    ) -> typing.Tuple[cohere.Client, typing.List[httpx.Request]]:
        seen: typing.List[httpx.Request] = []
        client = cohere.Client(
            api_key="n/a", httpx_client=httpx.Client(transport=httpx.MockTransport(_make_handler(seen, body)))
        )
        return client, seen

    def _async_client(
        self, body: typing.Dict[str, typing.Any]
    ) -> typing.Tuple[cohere.AsyncClient, typing.List[httpx.Request]]:
        seen: typing.List[httpx.Request] = []
        client = cohere.AsyncClient(
            api_key="n/a", httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_make_handler(seen, body)))
        )
        return client, seen

    def test_sync_tokenize(self) -> None:
        client, seen = self._sync_client(TOKENIZE_BODY)
        with mock.patch("cohere.client.local_tokenizers.local_tokenize", _fail):
            self._check(lambda o: client.tokenize(text="a", model="command-a-03-2025", request_options=o), seen)

    def test_sync_detokenize(self) -> None:
        client, seen = self._sync_client(DETOKENIZE_BODY)
        with mock.patch("cohere.client.local_tokenizers.local_detokenize", _fail):
            self._check(lambda o: client.detokenize(tokens=[1], model="command-a-03-2025", request_options=o), seen)

    def test_async_tokenize(self) -> None:
        client, seen = self._async_client(TOKENIZE_BODY)
        with mock.patch("cohere.client.local_tokenizers.async_local_tokenize", _afail):
            self._check(
                lambda o: asyncio.run(client.tokenize(text="a", model="command-a-03-2025", request_options=o)), seen
            )

    def test_async_detokenize(self) -> None:
        client, seen = self._async_client(DETOKENIZE_BODY)
        with mock.patch("cohere.client.local_tokenizers.async_local_detokenize", _afail):
            self._check(
                lambda o: asyncio.run(client.detokenize(tokens=[1], model="command-a-03-2025", request_options=o)), seen
            )
