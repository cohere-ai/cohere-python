"""Regression tests: offline-tokenizer fallback must not mutate caller request_options."""

import unittest
from unittest.mock import AsyncMock, patch

import cohere
from cohere.base_client import AsyncBaseCohere, BaseCohere
from cohere.types import DetokenizeResponse, TokenizeResponse


class TestRequestOptionsNotMutated(unittest.IsolatedAsyncioTestCase):
    def _options(self):
        return {"additional_headers": {"x-test": "1"}, "timeout_in_seconds": 5}

    def _assert_unchanged_and_warned(self, options, sent):
        self.assertEqual(options, {"additional_headers": {"x-test": "1"}, "timeout_in_seconds": 5})
        self.assertEqual(sent["additional_headers"]["x-test"], "1")
        self.assertEqual(sent["additional_headers"]["sdk-api-warning-message"], "offline_tokenizer_failed")
        self.assertEqual(sent["timeout_in_seconds"], 5)
        self.assertIsNot(sent, options)
        self.assertIsNot(sent["additional_headers"], options["additional_headers"])

    def test_sync_tokenize_fallback(self) -> None:
        options = self._options()
        client = cohere.Client(api_key="test", base_url="https://example.com")
        with (
            patch("cohere.client.local_tokenizers.local_tokenize", side_effect=RuntimeError("offline failed")),
            patch.object(
                BaseCohere, "tokenize", return_value=TokenizeResponse(tokens=[1], token_strings=["a"])
            ) as mock,
        ):
            client.tokenize(text="hi", model="m", request_options=options)
        self._assert_unchanged_and_warned(options, mock.call_args.kwargs["request_options"])

    def test_sync_detokenize_fallback(self) -> None:
        options = self._options()
        client = cohere.Client(api_key="test", base_url="https://example.com")
        with (
            patch("cohere.client.local_tokenizers.local_detokenize", side_effect=RuntimeError("offline failed")),
            patch.object(BaseCohere, "detokenize", return_value=DetokenizeResponse(text="hi")) as mock,
        ):
            client.detokenize(tokens=[1], model="m", request_options=options)
        self._assert_unchanged_and_warned(options, mock.call_args.kwargs["request_options"])

    async def test_async_tokenize_fallback(self) -> None:
        options = self._options()
        client = cohere.AsyncClient(api_key="test", base_url="https://example.com")
        with (
            patch(
                "cohere.client.local_tokenizers.async_local_tokenize",
                new=AsyncMock(side_effect=RuntimeError("offline failed")),
            ),
            patch.object(
                AsyncBaseCohere,
                "tokenize",
                new=AsyncMock(return_value=TokenizeResponse(tokens=[1], token_strings=["a"])),
            ) as mock,
        ):
            await client.tokenize(text="hi", model="m", request_options=options)
        self._assert_unchanged_and_warned(options, mock.call_args.kwargs["request_options"])

    async def test_async_detokenize_fallback(self) -> None:
        options = self._options()
        client = cohere.AsyncClient(api_key="test", base_url="https://example.com")
        with (
            patch(
                "cohere.client.local_tokenizers.async_local_detokenize",
                new=AsyncMock(side_effect=RuntimeError("offline failed")),
            ),
            patch.object(
                AsyncBaseCohere, "detokenize", new=AsyncMock(return_value=DetokenizeResponse(text="hi"))
            ) as mock,
        ):
            await client.detokenize(tokens=[1], model="m", request_options=options)
        self._assert_unchanged_and_warned(options, mock.call_args.kwargs["request_options"])


if __name__ == "__main__":
    unittest.main()
