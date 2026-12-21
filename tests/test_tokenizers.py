import asyncio
import contextlib
import http.server
import threading
import time
import typing
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import requests
from tokenizers import Tokenizer, models

from cohere import AsyncClient, Client
from cohere.manually_maintained.tokenizers import async_get_hf_tokenizer, get_hf_tokenizer

HEAD_DELAY_SECONDS = 0.5


class TestTokenizerCache(unittest.IsolatedAsyncioTestCase):
    async def test_same_model_name_can_have_different_tokenizers(self) -> None:
        def model(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"tokenizer_url": f"https://{request.url.host}/tokenizer.json"})

        def download(url: str, **_: typing.Any) -> Mock:
            vocab = {
                "https://a.test/tokenizer.json": {"red": 0, "blue": 1},
                "https://b.test/tokenizer.json": {"blue": 0, "red": 1},
            }[url]
            return Mock(text=Tokenizer(models.WordLevel(vocab)).to_str())

        with patch.object(requests, "head"), patch.object(requests, "get", side_effect=download) as get:
            for host, token_id in (("a.test", 0), ("b.test", 1)):
                http = httpx.Client(transport=httpx.MockTransport(model))
                base_url = f"https://{host}"
                with Client(api_key="test", base_url=base_url, httpx_client=http) as client:
                    self.assertEqual(client.tokenize(model="shared", text="red").tokens, [token_id])
                    self.assertEqual(client.detokenize(model="shared", tokens=[token_id]).text, "red")

                async_http = httpx.AsyncClient(transport=httpx.MockTransport(model))
                async with AsyncClient(api_key="test", base_url=base_url, httpx_client=async_http) as async_client:
                    self.assertEqual((await async_client.tokenize(model="shared", text="red")).tokens, [token_id])
                    self.assertEqual((await async_client.detokenize(model="shared", tokens=[token_id])).text, "red")

            self.assertEqual(get.call_count, 4)  # One download per client, reused for detokenization.


class _SlowHeadMissingGetHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: typing.Any) -> None:
        pass

    def do_HEAD(self) -> None:
        time.sleep(HEAD_DELAY_SECONDS)
        self.send_response(200)
        self.send_header("Content-Length", "10")
        self.end_headers()

    def do_GET(self) -> None:
        self.send_response(404)
        self.end_headers()


class _FakeClient:
    def __init__(self, tokenizer_url: str, is_async: bool) -> None:
        model = SimpleNamespace(tokenizer_url=tokenizer_url)

        def get(_: str) -> SimpleNamespace:
            return model

        async def async_get(_: str) -> SimpleNamespace:
            return model

        self.models = SimpleNamespace(get=async_get if is_async else get)

    def _cache_get(self, _: str) -> None:
        return None


class TestHfTokenizerDownload(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHeadMissingGetHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/tokenizer.json"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_sync_raises_http_error(self) -> None:
        with self.assertRaises(requests.HTTPError):
            get_hf_tokenizer(_FakeClient(self.url, is_async=False), "m")  # type: ignore[arg-type]

    async def test_async_raises_http_error(self) -> None:
        with self.assertRaises(requests.HTTPError):
            await async_get_hf_tokenizer(_FakeClient(self.url, is_async=True), "m")  # type: ignore[arg-type]

    async def test_async_does_not_block_event_loop(self) -> None:
        stalls: typing.List[float] = []

        async def tick() -> None:
            while True:
                start = time.monotonic()
                await asyncio.sleep(0.02)
                stalls.append(time.monotonic() - start - 0.02)

        ticker = asyncio.create_task(tick())
        with contextlib.suppress(Exception):
            await async_get_hf_tokenizer(_FakeClient(self.url, is_async=True), "m")  # type: ignore[arg-type]
        ticker.cancel()

        self.assertLess(max(stalls), HEAD_DELAY_SECONDS / 2)
