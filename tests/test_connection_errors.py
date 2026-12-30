"""Tests for SDK connection and timeout exception wrapping (#861)."""

import httpx
import pytest

import cohere


class _FailingSyncTransport(httpx.BaseTransport):
    def __init__(self, exc: httpx.RequestError) -> None:
        self._exc = exc

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise self._exc


class _FailingAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, exc: httpx.RequestError) -> None:
        self._exc = exc

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise self._exc


def test_top_level_exports_and_inheritance() -> None:
    assert issubclass(cohere.APIConnectionError, httpx.TransportError)
    assert issubclass(cohere.APIConnectionError, httpx.RequestError)
    assert issubclass(cohere.APITimeoutError, cohere.APIConnectionError)
    assert issubclass(cohere.APITimeoutError, httpx.TimeoutException)
    assert issubclass(cohere.APITimeoutError, httpx.TransportError)


def test_sync_connect_error_wrapped() -> None:
    orig = httpx.ConnectError("connection refused")
    client = cohere.ClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.Client(transport=_FailingSyncTransport(orig)),
    )

    with pytest.raises(cohere.APIConnectionError) as exc_info:
        client.rerank(model="rerank-v3.5", query="q", documents=["a"])

    assert not isinstance(exc_info.value, cohere.APITimeoutError)
    assert isinstance(exc_info.value, httpx.RequestError)
    assert exc_info.value.__cause__ is orig


def test_sync_timeout_error_wrapped() -> None:
    orig = httpx.ReadTimeout("timed out")
    client = cohere.ClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.Client(transport=_FailingSyncTransport(orig)),
    )

    with pytest.raises(cohere.APITimeoutError) as exc_info:
        client.rerank(model="rerank-v3.5", query="q", documents=["a"])

    assert isinstance(exc_info.value, cohere.APIConnectionError)
    assert isinstance(exc_info.value, httpx.TimeoutException)
    assert exc_info.value.__cause__ is orig


def test_sync_stream_error_wrapped() -> None:
    orig = httpx.RemoteProtocolError("peer closed connection")
    client = cohere.ClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.Client(transport=_FailingSyncTransport(orig)),
    )

    with pytest.raises(cohere.APIConnectionError) as exc_info:
        list(
            client.chat_stream(
                model="command-a-03-2025",
                messages=[cohere.UserChatMessageV2(content="hi")],
            )
        )

    assert exc_info.value.__cause__ is orig


@pytest.mark.asyncio
async def test_async_connect_error_wrapped() -> None:
    orig = httpx.ConnectError("dns lookup failed")
    client = cohere.AsyncClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.AsyncClient(transport=_FailingAsyncTransport(orig)),
    )

    with pytest.raises(cohere.APIConnectionError) as exc_info:
        await client.rerank(model="rerank-v3.5", query="q", documents=["a"])

    assert exc_info.value.__cause__ is orig


@pytest.mark.asyncio
async def test_async_timeout_error_wrapped() -> None:
    orig = httpx.ConnectTimeout("connect timed out")
    client = cohere.AsyncClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.AsyncClient(transport=_FailingAsyncTransport(orig)),
    )

    with pytest.raises(cohere.APITimeoutError) as exc_info:
        await client.rerank(model="rerank-v3.5", query="q", documents=["a"])

    assert isinstance(exc_info.value, cohere.APIConnectionError)
    assert isinstance(exc_info.value, httpx.TimeoutException)
    assert exc_info.value.__cause__ is orig


@pytest.mark.asyncio
async def test_async_stream_error_wrapped() -> None:
    orig = httpx.ReadTimeout("stream timed out")
    client = cohere.AsyncClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.AsyncClient(transport=_FailingAsyncTransport(orig)),
    )

    with pytest.raises(cohere.APITimeoutError) as exc_info:
        async for _ in client.chat_stream(
            model="command-a-03-2025",
            messages=[cohere.UserChatMessageV2(content="hi")],
        ):
            pass

    assert exc_info.value.__cause__ is orig


def test_non_transport_request_errors_not_wrapped() -> None:
    for err in (httpx.DecodingError("bad gzip"), httpx.TooManyRedirects("loop")):
        client = cohere.ClientV2(
            api_key="dummy",
            max_retries=0,
            httpx_client=httpx.Client(transport=_FailingSyncTransport(err)),
        )
        with pytest.raises(type(err)) as exc_info:
            client.rerank(model="rerank-v3.5", query="q", documents=["a"])
        assert not isinstance(exc_info.value, cohere.APIConnectionError)


def test_sse_error_not_wrapped_as_connection_error() -> None:
    from cohere.core.http_sse._exceptions import SSEError

    class _NonSseTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "application/json"}, content=b"{}")

    client = cohere.ClientV2(
        api_key="dummy",
        max_retries=0,
        httpx_client=httpx.Client(transport=_NonSseTransport()),
    )
    with pytest.raises(SSEError) as exc_info:
        list(
            client.chat_stream(
                model="command-a-03-2025",
                messages=[cohere.UserChatMessageV2(content="hi")],
            )
        )
    assert not isinstance(exc_info.value, cohere.APIConnectionError)
