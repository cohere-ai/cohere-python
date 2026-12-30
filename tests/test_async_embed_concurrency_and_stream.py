"""Regression tests for AsyncClient.embed() bounded concurrency and AsyncClient.embed_stream() (#871)."""

import asyncio
from unittest.mock import patch

import pytest

import cohere
from cohere import EmbeddingsFloatsEmbedResponse


@pytest.mark.asyncio
async def test_async_embed_respects_max_concurrency_and_preserves_order() -> None:
    client = cohere.AsyncClient(api_key="dummy")
    in_flight = 0
    peak_in_flight = 0

    async def fake_base_embed(self, *, texts, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return EmbeddingsFloatsEmbedResponse(
            response_type="embeddings_floats",
            id=f"batch-{texts[0]}",
            texts=list(texts),
            embeddings=[[float(i)] for i in range(len(texts))],
        )

    texts = [f"t-{i}" for i in range(96 * 5)]
    with patch("cohere.client.AsyncBaseCohere.embed", new=fake_base_embed):
        resp = await client.embed(texts=texts, max_concurrency=2)

    assert peak_in_flight == 2
    assert resp.texts == texts


@pytest.mark.asyncio
async def test_async_embed_invalid_max_concurrency_raises() -> None:
    client = cohere.AsyncClient(api_key="dummy")
    with pytest.raises(ValueError, match="max_concurrency"):
        await client.embed(texts=["hello"], max_concurrency=0)


@pytest.mark.asyncio
async def test_async_embed_stream_yields_batches_incrementally() -> None:
    client = cohere.AsyncClient(api_key="dummy")
    batch_calls = []

    async def fake_base_embed(self, *, texts, **kwargs):  # type: ignore[no-untyped-def]
        batch_calls.append(list(texts))
        return EmbeddingsFloatsEmbedResponse(
            response_type="embeddings_floats",
            id="b",
            texts=list(texts),
            embeddings=[[float(len(t))] for t in texts],
        )

    with patch("cohere.client.AsyncBaseCohere.embed", new=fake_base_embed):
        results = [item async for item in client.embed_stream(texts=["a", "bb", "ccc", "dddd", "eeeee"], batch_size=2)]

    assert len(batch_calls) == 3
    assert [r.index for r in results] == [0, 1, 2, 3, 4]
    assert [r.text for r in results] == ["a", "bb", "ccc", "dddd", "eeeee"]
    assert [r.embedding for r in results] == [[1.0], [2.0], [3.0], [4.0], [5.0]]


@pytest.mark.asyncio
async def test_async_embed_stream_empty_and_invalid_batch_size() -> None:
    client = cohere.AsyncClient(api_key="dummy")
    empty = [item async for item in client.embed_stream(texts=[])]
    assert empty == []

    with pytest.raises(ValueError, match="batch_size"):
        async for _ in client.embed_stream(texts=["a"], batch_size=0):
            pass


@pytest.mark.asyncio
async def test_async_embed_cancels_queued_batches_on_failure() -> None:
    client = cohere.AsyncClient(api_key="dummy")
    started = 0

    async def failing_embed(self, *, texts, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal started
        started += 1
        if started == 1:
            await asyncio.sleep(0.01)
            raise RuntimeError("boom")
        await asyncio.sleep(0.05)
        return EmbeddingsFloatsEmbedResponse(
            response_type="embeddings_floats",
            id="b",
            texts=list(texts),
            embeddings=[[0.0] for _ in texts],
        )

    texts = [f"t-{i}" for i in range(96 * 6)]
    with patch("cohere.client.AsyncBaseCohere.embed", new=failing_embed):
        with pytest.raises(RuntimeError, match="boom"):
            await client.embed(texts=texts, max_concurrency=1)

    await asyncio.sleep(0.03)
    assert started == 1


@pytest.mark.asyncio
async def test_async_client_v2_embed_stream_uses_v2_endpoint_and_params() -> None:
    client = cohere.AsyncClientV2(api_key="dummy")
    captured_kwargs = []

    async def fake_v2_embed(self, **kwargs):  # type: ignore[no-untyped-def]
        captured_kwargs.append(kwargs)
        return cohere.EmbedByTypeResponse(
            id="v2-1",
            embeddings=cohere.EmbedByTypeResponseEmbeddings(float_=[[1.0, 2.0] for _ in kwargs["texts"]]),
        )

    with patch("cohere.client_v2.AsyncV2Client.embed", new=fake_v2_embed):
        items = [
            item
            async for item in client.embed_stream(
                model="embed-v4.0",
                input_type="search_document",
                texts=["hello", "world", "!"],
                output_dimension=256,
                priority=1,
                batch_size=2,
            )
        ]

    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["output_dimension"] == 256
    assert captured_kwargs[0]["priority"] == 1
    assert [i.index for i in items] == [0, 1, 2]
    assert [i.text for i in items] == ["hello", "world", "!"]
