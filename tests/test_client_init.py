import os
import typing
import unittest

import httpx

import cohere
from cohere import ToolMessage, UserMessage, AssistantMessage

import importlib.util
HAS_BOTO3 = importlib.util.find_spec("boto3") is not None


class RequestSent(Exception):
    pass


def _raise_request_sent(request: httpx.Request) -> httpx.Response:
    raise RequestSent()


class TestClientInit(unittest.TestCase):
    @unittest.skipUnless(HAS_BOTO3, "boto3 not installed")
    def test_aws_inits(self) -> None:
        cohere.BedrockClient()
        cohere.BedrockClientV2()
        cohere.SagemakerClient()
        cohere.SagemakerClientV2()

    def test_inits(self) -> None:
        cohere.Client(api_key="n/a")
        cohere.ClientV2(api_key="n/a")

    def test_response_format_none_reaches_request(self) -> None:
        co = cohere.ClientV2(api_key="n/a", httpx_client=httpx.Client(transport=httpx.MockTransport(_raise_request_sent)))
        with self.assertRaises(RequestSent):
            co.chat(model="command-a-03-2025", messages=[cohere.UserChatMessageV2(content="hi")], response_format=None)
