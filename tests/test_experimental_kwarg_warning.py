import asyncio
import typing
import unittest
from unittest import mock

import httpx

import cohere
from cohere.client import experimental_kwarg_decorator

WARNING = "The `response_format.schema` parameter is an experimental feature"
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}}


class RequestSent(Exception):
    pass


def _raise_request_sent(request: httpx.Request) -> httpx.Response:
    raise RequestSent()


def _sync_client(cls: typing.Any) -> typing.Any:
    return cls(api_key="n/a", httpx_client=httpx.Client(transport=httpx.MockTransport(_raise_request_sent)))


def _async_client(cls: typing.Any) -> typing.Any:
    return cls(api_key="n/a", httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_raise_request_sent)))


class TestCheckKwarg(unittest.TestCase):
    def _warns(self, **kwargs: typing.Any) -> bool:
        wrapped = experimental_kwarg_decorator(lambda **_: None, "response_format.schema")
        with mock.patch("cohere.client.logger") as logger:
            wrapped(**kwargs)
        return any(WARNING in call.args[0] for call in logger.warning.call_args_list)

    def test_omitted(self) -> None:
        self.assertFalse(self._warns())

    def test_explicit_none(self) -> None:
        self.assertFalse(self._warns(response_format=None))

    def test_dict_without_schema(self) -> None:
        self.assertFalse(self._warns(response_format={"type": "json_object"}))

    def test_dict_with_schema(self) -> None:
        self.assertTrue(self._warns(response_format={"type": "json_object", "schema": SCHEMA}))

    def test_unexpected_type(self) -> None:
        self.assertFalse(self._warns(response_format="json_object"))


class TestResponseFormatNone(unittest.TestCase):
    def test_sync_clients(self) -> None:
        for cls in (cohere.Client, cohere.ClientV2):
            client = _sync_client(cls)
            kwargs: typing.Dict[str, typing.Any] = {"model": "command-a-03-2025", "response_format": None}
            if cls is cohere.Client:
                kwargs["message"] = "hi"
            else:
                kwargs["messages"] = [{"role": "user", "content": "hi"}]
            with self.subTest(cls=cls.__name__, method="chat"), self.assertRaises(RequestSent):
                client.chat(**kwargs)
            with self.subTest(cls=cls.__name__, method="chat_stream"), self.assertRaises(RequestSent):
                list(client.chat_stream(**kwargs))

    def test_async_clients(self) -> None:
        async def run(cls: typing.Any, kwargs: typing.Dict[str, typing.Any]) -> None:
            client = _async_client(cls)
            with self.subTest(cls=cls.__name__, method="chat"), self.assertRaises(RequestSent):
                await client.chat(**kwargs)
            with self.subTest(cls=cls.__name__, method="chat_stream"), self.assertRaises(RequestSent):
                async for _ in client.chat_stream(**kwargs):
                    pass

        asyncio.run(run(cohere.AsyncClient, {"model": "command-a-03-2025", "message": "hi", "response_format": None}))
        asyncio.run(
            run(
                cohere.AsyncClientV2,
                {
                    "model": "command-a-03-2025",
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": None,
                },
            )
        )
