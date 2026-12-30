"""Regression tests for lazy ThreadPoolExecutor lifecycle, .close()/.aclose(), and httpx_client ownership (#869)."""

import inspect
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

import cohere


def test_init_defaults_do_not_instantiate_thread_pool_executors() -> None:
    for cls in (cohere.Client, cohere.AsyncClient, cohere.ClientV2, cohere.AsyncClientV2):
        sig = inspect.signature(cls.__init__)
        assert sig.parameters["thread_pool_executor"].default is None


def test_sync_client_lazy_executor_and_close_owned_resources() -> None:
    client = cohere.Client(api_key="dummy")
    assert client._executor is None
    executor = client._get_executor()
    assert isinstance(executor, ThreadPoolExecutor)

    client.close()
    assert client._executor is None
    assert client._client_wrapper.httpx_client.httpx_client.is_closed


def test_sync_client_does_not_close_user_supplied_httpx_client_or_executor() -> None:
    custom_http = httpx.Client()
    custom_exec = ThreadPoolExecutor(max_workers=2)
    try:
        with cohere.Client(api_key="dummy", httpx_client=custom_http, thread_pool_executor=custom_exec) as client:
            assert client._get_executor() is custom_exec

        assert not custom_http.is_closed
        # Custom executor should still accept work
        assert custom_exec.submit(lambda: 42).result() == 42
    finally:
        custom_http.close()
        custom_exec.shutdown(wait=True)


@pytest.mark.asyncio
async def test_async_client_aclose_and_user_httpx_ownership() -> None:
    owned_client = cohere.AsyncClient(api_key="dummy")
    assert owned_client._executor is None
    await owned_client.aclose()
    assert owned_client._client_wrapper.httpx_client.httpx_client.is_closed

    custom_async_http = httpx.AsyncClient()
    try:
        async with cohere.AsyncClientV2(api_key="dummy", httpx_client=custom_async_http):
            pass
        assert not custom_async_http.is_closed
    finally:
        await custom_async_http.aclose()


def test_aws_and_oci_subclasses_close_their_internal_httpx_client() -> None:
    from unittest.mock import MagicMock, patch

    from cohere.aws_client import AwsClient, AwsClientV2
    from cohere.oci_client import OciClient, OciClientV2

    with patch("cohere.aws_client.get_event_hooks", return_value={}):
        for aws_cls in (AwsClient, AwsClientV2):
            with aws_cls(service="bedrock", aws_region="us-east-1") as c:
                assert c._owns_httpx_client is True
            assert c._client_wrapper.httpx_client.httpx_client.is_closed

    with patch("cohere.oci_client._load_oci_config", return_value={"region": "us-chicago-1", "signer": MagicMock()}), patch(
        "cohere.oci_client.get_event_hooks", return_value={}
    ):
        for oci_cls in (OciClient, OciClientV2):
            with oci_cls(oci_region="us-chicago-1", oci_compartment_id="ocid1.compartment.oc1..test") as c:
                assert c._owns_httpx_client is True
            assert c._client_wrapper.httpx_client.httpx_client.is_closed
