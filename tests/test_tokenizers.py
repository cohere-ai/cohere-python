import asyncio
import contextlib
import http.server
import threading
import time
import typing
import unittest
from types import SimpleNamespace

import requests

from cohere.manually_maintained.tokenizers import async_get_hf_tokenizer, get_hf_tokenizer

HEAD_DELAY_SECONDS = 0.5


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
