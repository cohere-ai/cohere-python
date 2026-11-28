import inspect
import os
import typing
import unittest
import warnings

import cohere
from cohere import ToolMessage, UserMessage, AssistantMessage

import importlib.util
HAS_BOTO3 = importlib.util.find_spec("boto3") is not None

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

    def test_inits_without_deprecation_warnings(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            cohere.Client(api_key="n/a")
            cohere.ClientV2(api_key="n/a")
            async_client = cohere.AsyncClient(api_key="n/a")
            cohere.AsyncClientV2(api_key="n/a")
        self.assertTrue(inspect.iscoroutinefunction(async_client.chat))

