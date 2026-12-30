"""Regression tests for BaseCohere parameter forwarding, functools.wraps, and V2 experimental kwarg check (#872)."""

import logging
from unittest.mock import patch

import pytest

import cohere


def test_sync_clients_forward_base_cohere_params() -> None:
    for cls in (cohere.Client, cohere.ClientV2):
        client = cls(
            api_key="dummy",
            headers={"X-Custom-Header": "abc"},
            stream_reconnection_enabled=False,
            max_stream_reconnection_attempts=3,
            follow_redirects=False,
            logging={"level": "debug", "silent": False},
        )
        wrapper = client._client_wrapper
        assert wrapper.get_custom_headers() == {"X-Custom-Header": "abc"}
        assert wrapper.get_stream_reconnection_enabled() is False
        assert wrapper.get_max_stream_reconnection_attempts() == 3
        assert wrapper.httpx_client.httpx_client.follow_redirects is False


@pytest.mark.asyncio
async def test_async_clients_forward_base_cohere_params_including_async_token() -> None:
    async def get_token() -> str:
        return "async-secret"

    for cls in (cohere.AsyncClient, cohere.AsyncClientV2):
        client = cls(
            api_key="dummy",
            headers={"X-Async-Header": "xyz"},
            async_token=get_token,
            stream_reconnection_enabled=False,
            max_stream_reconnection_attempts=5,
            follow_redirects=False,
        )
        wrapper = client._client_wrapper
        headers = await wrapper.async_get_headers()
        assert headers["X-Async-Header"] == "xyz"
        assert headers["Authorization"] == "Bearer async-secret"
        assert wrapper.get_stream_reconnection_enabled() is False
        assert wrapper.get_max_stream_reconnection_attempts() == 5


def test_decorators_preserve_wrapped_metadata() -> None:
    client = cohere.ClientV2(api_key="dummy")
    assert hasattr(client.chat, "__wrapped__")
    assert hasattr(client.chat_stream, "__wrapped__")


def test_client_v2_experimental_warning_checks_json_schema(caplog: pytest.LogCaptureFixture) -> None:
    with patch("cohere.v2.client.V2Client.chat", return_value="ok"):
        client = cohere.ClientV2(api_key="dummy", log_warning_experimental_features=True)
        with caplog.at_level(logging.WARNING, logger="cohere.client"):
            client.chat(
                model="command-a-03-2025",
                messages=[],
                response_format={"type": "json_object", "json_schema": {"type": "object"}},  # type: ignore[arg-type]
            )
    assert "response_format.json_schema" in caplog.text
