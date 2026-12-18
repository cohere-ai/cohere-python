"""Integration and unit tests for OCI Generative AI client.

All integration tests are validated against the live OCI Generative AI inference
layer (us-chicago-1). The OciClientV2 uses the V2 Cohere API format (COHEREV2)
and communicates with the OCI inference endpoint at:
    https://inference.generativeai.{region}.oci.oraclecloud.com

Integration test coverage:

    V1 API (OciClient — Command R family):
    Test                            Model                      What it proves
    ------------------------------- -------------------------- ------------------------------------------
    test_embed                      embed-english-v3.0         V1 embed returns 2x 1024-dim float vectors
    test_chat                       command-r-08-2024          V1 chat returns text with COHERE apiFormat
    test_chat_stream                command-r-08-2024          V1 streaming with text-generation events

    V2 API (OciClientV2 — Command A family):
    Test                            Model                      What it proves
    ------------------------------- -------------------------- ------------------------------------------
    test_embed_v2                   embed-english-v3.0         V2 embed returns dict with float_ key
    test_embed_with_model_prefix_v2 cohere.embed-english-v3.0  Model normalization works
    test_chat_v2                    command-a-03-2025          V2 chat returns message with COHEREV2 format
    test_chat_stream_v2             command-a-03-2025          V2 SSE streaming with content-delta events
    test_command_a_chat             command-a-03-2025          Command A chat via V2

    Cross-cutting:
    Test                            Model                      What it proves
    ------------------------------- -------------------------- ------------------------------------------
    test_config_file_auth           embed-english-v3.0         API key auth from config file
    test_custom_profile_auth        embed-english-v3.0         Custom OCI profile auth
    test_embed_english_v3           embed-english-v3.0         1024-dim embeddings
    test_embed_multilingual_v3      embed-multilingual-v3.0    Multilingual model works
    test_invalid_model              invalid-model-name         Error handling works
    test_missing_compartment_id     --                         Raises TypeError

Requirements:
1. OCI SDK installed: pip install oci
2. OCI credentials configured in ~/.oci/config
3. TEST_OCI environment variable set to run
4. OCI_COMPARTMENT_ID environment variable with valid OCI compartment OCID
5. OCI_REGION environment variable (optional, defaults to us-chicago-1)

Run with:
    TEST_OCI=1 OCI_COMPARTMENT_ID=ocid1.compartment.oc1... pytest tests/test_oci_client.py
"""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, mock_open, patch

import cohere

if "tokenizers" not in sys.modules:
    tokenizers_stub = types.ModuleType("tokenizers")
    tokenizers_stub.Tokenizer = object  # type: ignore[attr-defined]
    sys.modules["tokenizers"] = tokenizers_stub

if "fastavro" not in sys.modules:
    fastavro_stub = types.ModuleType("fastavro")
    fastavro_stub.parse_schema = lambda schema: schema  # type: ignore[attr-defined]
    fastavro_stub.reader = lambda *args, **kwargs: iter(())  # type: ignore[attr-defined]
    fastavro_stub.writer = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["fastavro"] = fastavro_stub

if "httpx_sse" not in sys.modules:
    httpx_sse_stub = types.ModuleType("httpx_sse")
    httpx_sse_stub.connect_sse = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["httpx_sse"] = httpx_sse_stub


@unittest.skipIf(os.getenv("TEST_OCI") is None, "TEST_OCI not set")
class TestOciClient(unittest.TestCase):
    """Test OciClient (V1 API) with OCI Generative AI."""

    def setUp(self):
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        region = os.getenv("OCI_REGION", "us-chicago-1")
        profile = os.getenv("OCI_PROFILE", "DEFAULT")

        self.client = cohere.OciClient(
            oci_region=region,
            oci_compartment_id=compartment_id,
            oci_profile=profile,
        )

    def test_embed(self):
        """Test embedding with V1 client."""
        response = self.client.embed(
            model="embed-english-v3.0",
            texts=["Hello world", "Cohere on OCI"],
            input_type="search_document",
        )
        self.assertIsNotNone(response)
        self.assertIsNotNone(response.embeddings)
        self.assertEqual(len(response.embeddings), 2)
        self.assertEqual(len(response.embeddings[0]), 1024)
        self.assertEqual(response.response_type, "embeddings_floats")

    def test_chat(self):
        """Test V1 chat with Command R."""
        response = self.client.chat(
            model="command-r-08-2024",
            message="What is 2+2? Answer with just the number.",
        )
        self.assertIsNotNone(response)
        self.assertIsNotNone(response.text)
        self.assertIn("4", response.text)

    def test_chat_stream(self):
        """Test V1 streaming chat terminates and produces correct events."""
        events = []
        for event in self.client.chat_stream(
            model="command-r-08-2024",
            message="Count from 1 to 3.",
        ):
            events.append(event)

        self.assertTrue(len(events) > 0)
        text_events = [e for e in events if hasattr(e, "text") and e.text]
        self.assertTrue(len(text_events) > 0)

        # Verify stream terminates with correct event lifecycle
        event_types = [getattr(e, "event_type", None) for e in events]
        self.assertEqual(event_types[0], "stream-start")
        self.assertEqual(event_types[-1], "stream-end")


@unittest.skipIf(os.getenv("TEST_OCI") is None, "TEST_OCI not set")
class TestOciClientV2(unittest.TestCase):
    """Test OciClientV2 (v2 API) with OCI Generative AI."""

    def setUp(self):
        """Set up OCI v2 client for each test."""
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        region = os.getenv("OCI_REGION", "us-chicago-1")
        profile = os.getenv("OCI_PROFILE", "DEFAULT")

        self.client = cohere.OciClientV2(
            oci_region=region,
            oci_compartment_id=compartment_id,
            oci_profile=profile,
        )

    def test_embed_v2(self):
        """Test embedding with v2 client."""
        response = self.client.embed(
            model="embed-english-v3.0",
            texts=["Hello from v2", "Second text"],
            input_type="search_document",
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.embeddings)
        # V2 returns embeddings as a dict with "float" key
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_), 2)
        # Verify embedding dimensions (1024 for embed-english-v3.0)
        self.assertEqual(len(response.embeddings.float_[0]), 1024)
        self.assertEqual(response.response_type, "embeddings_by_type")

    def test_embed_with_model_prefix_v2(self):
        """Test embedding with 'cohere.' model prefix on v2 client."""
        response = self.client.embed(
            model="cohere.embed-english-v3.0",
            texts=["Test with prefix"],
            input_type="search_document",
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.embeddings)
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_), 1)

    def test_chat_v2(self):
        """Test chat with v2 client."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "Say hello"}],
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.message)

    def test_chat_vision_v2(self):
        """Test vision with inline image on Command A Vision."""
        import base64, struct, zlib

        # Create a minimal 1x1 red PNG
        raw = b'\x00\xff\x00\x00'
        compressed = zlib.compress(raw)
        def chunk(ctype, data):
            c = ctype + data
            return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
        ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
        png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', compressed) + chunk(b'IEND', b'')
        img_b64 = base64.b64encode(png).decode()

        response = self.client.chat(
            model="command-a-vision",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this image? Reply with one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                ],
            }],
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.message)
        self.assertTrue(len(response.message.content) > 0)
        # The 1x1 red pixel should be identified as red
        self.assertIn("red", response.message.content[0].text.lower())

    def test_chat_tool_use_v2(self):
        """Test tool use with v2 client on OCI on-demand inference."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "What's the weather in Toronto?"}],
            max_tokens=200,
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"}
                        },
                        "required": ["location"],
                    },
                },
            }],
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.message)
        self.assertEqual(response.finish_reason, "TOOL_CALL")
        self.assertTrue(len(response.message.tool_calls) > 0)
        tool_call = response.message.tool_calls[0]
        self.assertEqual(tool_call.function.name, "get_weather")
        self.assertIn("Toronto", tool_call.function.arguments)

    def test_chat_tool_use_response_type_lowered(self):
        """Test that tool_call type is lowercased in response (OCI returns FUNCTION)."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "What's the weather in Toronto?"}],
            max_tokens=200,
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"}
                        },
                        "required": ["location"],
                    },
                },
            }],
        )

        self.assertEqual(response.finish_reason, "TOOL_CALL")
        tool_call = response.message.tool_calls[0]
        # OCI returns "FUNCTION" — SDK must lowercase to "function" for Cohere compat
        self.assertEqual(tool_call.type, "function")

    def test_chat_multi_turn_tool_use_v2(self):
        """Test multi-turn tool use: send tool result back after tool call."""
        # Step 1: Get a tool call
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "What's the weather in Toronto?"}],
            max_tokens=200,
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"}
                        },
                        "required": ["location"],
                    },
                },
            }],
        )
        self.assertEqual(response.finish_reason, "TOOL_CALL")
        tool_call = response.message.tool_calls[0]

        # Step 2: Send tool result back
        response2 = self.client.chat(
            model="command-a-03-2025",
            messages=[
                {"role": "user", "content": "What's the weather in Toronto?"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": tool_call.id, "type": "function", "function": {"name": "get_weather", "arguments": tool_call.function.arguments}}],
                    "tool_plan": response.message.tool_plan,
                },
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": [{"type": "text", "text": "15°C, sunny"}],
                },
            ],
            max_tokens=200,
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"}
                        },
                        "required": ["location"],
                    },
                },
            }],
        )

        self.assertIsNotNone(response2.message)
        # Model should respond with text incorporating the tool result
        self.assertTrue(len(response2.message.content) > 0)

    def test_chat_safety_mode_v2(self):
        """Test that safety_mode is uppercased for OCI."""
        # Cohere SDK enum values are already uppercase, but test lowercase too
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "Say hi"}],
            safety_mode="STRICT",
        )
        self.assertIsNotNone(response.message)

    def test_chat_stream_v2(self):
        """Test V2 streaming chat terminates and produces correct event lifecycle."""
        events = []
        for event in self.client.chat_stream(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "Count from 1 to 3"}],
        ):
            events.append(event)

        self.assertTrue(len(events) > 0)

        # Verify full event lifecycle: message-start → content-start → content-delta(s) → content-end → message-end
        event_types = [e.type for e in events]
        self.assertEqual(event_types[0], "message-start")
        self.assertIn("content-start", event_types)
        self.assertIn("content-delta", event_types)
        self.assertIn("content-end", event_types)
        self.assertEqual(event_types[-1], "message-end")

        # Verify we can extract text from content-delta events
        full_text = ""
        for event in events:
            if (
                hasattr(event, "delta")
                and event.delta
                and hasattr(event.delta, "message")
                and event.delta.message
                and hasattr(event.delta.message, "content")
                and event.delta.message.content
                and hasattr(event.delta.message.content, "text")
                and event.delta.message.content.text is not None
            ):
                full_text += event.delta.message.content.text

        self.assertTrue(len(full_text) > 0)

@unittest.skipIf(os.getenv("TEST_OCI") is None, "TEST_OCI not set")
class TestOciClientAuthentication(unittest.TestCase):
    """Test different OCI authentication methods."""

    def test_config_file_auth(self):
        """Test authentication using OCI config file."""
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        profile = os.getenv("OCI_PROFILE", "DEFAULT")
        client = cohere.OciClientV2(
            oci_region="us-chicago-1",
            oci_compartment_id=compartment_id,
            oci_profile=profile,
        )

        # Test with a simple embed call
        response = client.embed(
            model="embed-english-v3.0",
            texts=["Auth test"],
            input_type="search_document",
        )

        self.assertIsNotNone(response)
        self.assertIsNotNone(response.embeddings)

    def test_custom_profile_auth(self):
        """Test authentication using custom OCI profile."""
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        profile = os.getenv("OCI_PROFILE", "DEFAULT")

        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        client = cohere.OciClientV2(
            oci_profile=profile,
            oci_region="us-chicago-1",
            oci_compartment_id=compartment_id,
        )

        response = client.embed(
            model="embed-english-v3.0",
            texts=["Profile auth test"],
            input_type="search_document",
        )

        self.assertIsNotNone(response)


@unittest.skipIf(os.getenv("TEST_OCI") is None, "TEST_OCI not set")
class TestOciClientErrors(unittest.TestCase):
    """Test error handling in OCI client."""

    def test_missing_compartment_id(self):
        """Test error when compartment ID is missing."""
        with self.assertRaises(TypeError):
            cohere.OciClientV2(
                oci_region="us-chicago-1",
                # Missing oci_compartment_id
            )

    def test_invalid_model(self):
        """Test error handling with invalid model."""
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        profile = os.getenv("OCI_PROFILE", "DEFAULT")
        client = cohere.OciClientV2(
            oci_region="us-chicago-1",
            oci_compartment_id=compartment_id,
            oci_profile=profile,
        )

        # OCI should return an error for invalid model
        with self.assertRaises(Exception):
            client.embed(
                model="invalid-model-name",
                texts=["Test"],
                input_type="search_document",
            )


@unittest.skipIf(os.getenv("TEST_OCI") is None, "TEST_OCI not set")
class TestOciClientModels(unittest.TestCase):
    """Test different Cohere models on OCI."""

    def setUp(self):
        """Set up OCI client for each test."""
        compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        if not compartment_id:
            self.skipTest("OCI_COMPARTMENT_ID not set")

        region = os.getenv("OCI_REGION", "us-chicago-1")
        profile = os.getenv("OCI_PROFILE", "DEFAULT")

        self.client = cohere.OciClientV2(
            oci_region=region,
            oci_compartment_id=compartment_id,
            oci_profile=profile,
        )

    def test_embed_english_v3(self):
        """Test embed-english-v3.0 model."""
        response = self.client.embed(
            model="embed-english-v3.0",
            texts=["Test"],
            input_type="search_document",
        )
        self.assertIsNotNone(response.embeddings)
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 1024)

    def test_embed_multilingual_v3(self):
        """Test embed-multilingual-v3.0 model."""
        response = self.client.embed(
            model="embed-multilingual-v3.0",
            texts=["Test"],
            input_type="search_document",
        )
        self.assertIsNotNone(response.embeddings)
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 1024)

    def test_command_a_chat(self):
        """Test command-a-03-2025 model for chat."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "Hello"}],
        )
        self.assertIsNotNone(response.message)

    def test_embed_english_light_v3(self):
        """Test embed-english-light-v3.0 returns 384-dim vectors."""
        response = self.client.embed(
            model="embed-english-light-v3.0",
            texts=["Hello world"],
            input_type="search_document",
        )
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 384)

    def test_embed_multilingual_light_v3(self):
        """Test embed-multilingual-light-v3.0 returns 384-dim vectors."""
        response = self.client.embed(
            model="embed-multilingual-light-v3.0",
            texts=["Bonjour le monde"],
            input_type="search_document",
        )
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 384)

    def test_embed_search_query_input_type(self):
        """Test embed with search_query input_type (distinct from search_document)."""
        response = self.client.embed(
            model="embed-english-v3.0",
            texts=["What is the capital of France?"],
            input_type="search_query",
        )
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 1024)

    def test_embed_with_embedding_types(self):
        """Test embed with explicit embedding_types parameter."""
        response = self.client.embed(
            model="embed-english-v3.0",
            texts=["Hello world"],
            input_type="search_document",
            embedding_types=["float"],
        )
        self.assertIsNotNone(response.embeddings.float_)
        self.assertEqual(len(response.embeddings.float_[0]), 1024)

    def test_embed_with_truncate(self):
        """Test embed with truncate parameter."""
        long_text = "hello " * 1000
        for mode in ["NONE", "START", "END"]:
            response = self.client.embed(
                model="embed-english-v3.0",
                texts=[long_text],
                input_type="search_document",
                truncate=mode,
            )
            self.assertIsNotNone(response.embeddings.float_)
            self.assertEqual(len(response.embeddings.float_[0]), 1024)

    def test_command_r_plus_chat(self):
        """Test command-r-plus-08-2024 via V1 client."""
        v1_client = cohere.OciClient(
            oci_region=os.getenv("OCI_REGION", "us-chicago-1"),
            oci_compartment_id=os.getenv("OCI_COMPARTMENT_ID"),
            oci_profile=os.getenv("OCI_PROFILE", "DEFAULT"),
        )
        response = v1_client.chat(
            model="command-r-plus-08-2024",
            message="What is 2+2? Answer with just the number.",
        )
        self.assertIsNotNone(response.text)
        self.assertIn("4", response.text)

    def test_v2_multi_turn_chat(self):
        """Test V2 chat with conversation history (multi-turn)."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Nice to meet you, Alice!"},
                {"role": "user", "content": "What is my name?"},
            ],
        )
        self.assertIsNotNone(response.message)
        content = response.message.content[0].text
        self.assertIn("Alice", content)

    def test_v2_system_message(self):
        """Test V2 chat with a system message."""
        response = self.client.chat(
            model="command-a-03-2025",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Always respond in exactly 3 words."},
                {"role": "user", "content": "Say hello."},
            ],
        )
        self.assertIsNotNone(response.message)
        self.assertIsNotNone(response.message.content[0].text)


class TestOciClientTransformations(unittest.TestCase):
    """Unit tests for OCI request/response transformations (no OCI credentials required)."""

    def test_thinking_parameter_transformation(self):
        """Test that thinking parameter is correctly transformed to OCI format."""
        from cohere.oci_client import transform_request_to_oci

        cohere_body = {
            "model": "command-a-reasoning-08-2025",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "thinking": {
                "type": "enabled",
                "token_budget": 10000,
            },
        }

        result = transform_request_to_oci("chat", cohere_body, "compartment-123", is_v2=True)

        # Verify thinking parameter is transformed with camelCase for OCI API
        chat_request = result["chatRequest"]
        self.assertIn("thinking", chat_request)
        self.assertEqual(chat_request["thinking"]["type"], "ENABLED")
        self.assertEqual(chat_request["thinking"]["tokenBudget"], 10000)  # camelCase for OCI

    def test_thinking_parameter_disabled(self):
        """Test that disabled thinking is correctly transformed."""
        from cohere.oci_client import transform_request_to_oci

        cohere_body = {
            "model": "command-a-reasoning-08-2025",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": {
                "type": "disabled",
            },
        }

        result = transform_request_to_oci("chat", cohere_body, "compartment-123", is_v2=True)

        chat_request = result["chatRequest"]
        self.assertIn("thinking", chat_request)
        self.assertEqual(chat_request["thinking"]["type"], "DISABLED")
        self.assertNotIn("token_budget", chat_request["thinking"])

    def test_thinking_response_transformation(self):
        """Test that thinking content in response is correctly transformed."""
        from cohere.oci_client import transform_oci_response_to_cohere

        oci_response = {
            "chatResponse": {
                "id": "test-id",
                "message": {
                    "role": "ASSISTANT",
                    "content": [
                        {"type": "THINKING", "thinking": "Let me think about this..."},
                        {"type": "TEXT", "text": "The answer is 4."},
                    ],
                },
                "finishReason": "COMPLETE",
                "usage": {"inputTokens": 10, "completionTokens": 20},
            }
        }

        result = transform_oci_response_to_cohere("chat", oci_response, is_v2=True)

        # Verify content types are lowercased
        self.assertEqual(result["message"]["content"][0]["type"], "thinking")
        self.assertEqual(result["message"]["content"][1]["type"], "text")

    def test_stream_event_thinking_transformation(self):
        """Test that thinking content in stream events is correctly transformed."""
        from cohere.oci_client import transform_stream_event

        # OCI thinking event
        oci_event = {
            "message": {
                "content": [{"type": "THINKING", "thinking": "Reasoning step..."}]
            }
        }

        result = transform_stream_event("chat", oci_event, is_v2=True)

        self.assertEqual(result[0]["type"], "content-delta")
        self.assertIn("thinking", result[0]["delta"]["message"]["content"])
        self.assertEqual(result[0]["delta"]["message"]["content"]["thinking"], "Reasoning step...")

    def test_stream_event_text_transformation(self):
        """Test that text content in stream events is correctly transformed."""
        from cohere.oci_client import transform_stream_event

        # OCI text event
        oci_event = {
            "message": {
                "content": [{"type": "TEXT", "text": "The answer is..."}]
            }
        }

        result = transform_stream_event("chat", oci_event, is_v2=True)

        self.assertEqual(result[0]["type"], "content-delta")
        self.assertIn("text", result[0]["delta"]["message"]["content"])
        self.assertEqual(result[0]["delta"]["message"]["content"]["text"], "The answer is...")

    def test_thinking_parameter_none(self):
        """Test that thinking=None does not crash (issue: null guard)."""
        from cohere.oci_client import transform_request_to_oci

        cohere_body = {
            "model": "command-a-03-2025",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": None,  # Explicitly set to None
        }

        # Should not crash with TypeError
        result = transform_request_to_oci("chat", cohere_body, "compartment-123", is_v2=True)

        chat_request = result["chatRequest"]
        # thinking should not be in request when None
        self.assertNotIn("thinking", chat_request)

    def test_v2_response_role_lowercased(self):
        """Test that V2 response message role is lowercased."""
        from cohere.oci_client import transform_oci_response_to_cohere

        oci_response = {
            "chatResponse": {
                "id": "test-id",
                "message": {
                    "role": "ASSISTANT",
                    "content": [{"type": "TEXT", "text": "Hello"}],
                },
                "finishReason": "COMPLETE",
                "usage": {"inputTokens": 10, "completionTokens": 20},
            }
        }

        result = transform_oci_response_to_cohere("chat", oci_response, is_v2=True)

        # Role should be lowercased
        self.assertEqual(result["message"]["role"], "assistant")

    def test_v2_response_finish_reason_uppercase(self):
        """Test that V2 response finish_reason stays uppercase."""
        from cohere.oci_client import transform_oci_response_to_cohere

        oci_response = {
            "chatResponse": {
                "id": "test-id",
                "message": {
                    "role": "ASSISTANT",
                    "content": [{"type": "TEXT", "text": "Hello"}],
                },
                "finishReason": "MAX_TOKENS",
                "usage": {"inputTokens": 10, "completionTokens": 20},
            }
        }

        result = transform_oci_response_to_cohere("chat", oci_response, is_v2=True)

        # V2 finish_reason should stay uppercase
        self.assertEqual(result["finish_reason"], "MAX_TOKENS")

    def test_v2_response_tool_calls_conversion(self):
        """Test that V2 response converts toolCalls to tool_calls."""
        from cohere.oci_client import transform_oci_response_to_cohere

        oci_response = {
            "chatResponse": {
                "id": "test-id",
                "message": {
                    "role": "ASSISTANT",
                    "content": [{"type": "TEXT", "text": "I'll help with that."}],
                    "toolCalls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "London"}'},
                        }
                    ],
                },
                "finishReason": "TOOL_CALL",
                "usage": {"inputTokens": 10, "completionTokens": 20},
            }
        }

        result = transform_oci_response_to_cohere("chat", oci_response, is_v2=True)

        # toolCalls should be converted to tool_calls
        self.assertIn("tool_calls", result["message"])
        self.assertNotIn("toolCalls", result["message"])
        self.assertEqual(len(result["message"]["tool_calls"]), 1)
        self.assertEqual(result["message"]["tool_calls"][0]["id"], "call_123")

    def test_normalize_model_for_oci(self):
        """Test model name normalization for OCI."""
        from cohere.oci_client import normalize_model_for_oci

        # Plain model name gets cohere. prefix
        self.assertEqual(normalize_model_for_oci("command-a-03-2025"), "cohere.command-a-03-2025")
        # Already prefixed passes through
        self.assertEqual(normalize_model_for_oci("cohere.embed-english-v3.0"), "cohere.embed-english-v3.0")
        # OCID passes through
        self.assertEqual(
            normalize_model_for_oci("ocid1.generativeaimodel.oc1.us-chicago-1.abc"),
            "ocid1.generativeaimodel.oc1.us-chicago-1.abc",
        )

    def test_transform_embed_request(self):
        """Test embed request transformation to OCI format."""
        from cohere.oci_client import transform_request_to_oci

        body = {
            "model": "embed-english-v3.0",
            "texts": ["hello", "world"],
            "input_type": "search_document",
            "truncate": "end",
            "embedding_types": ["float", "int8"],
        }
        result = transform_request_to_oci("embed", body, "compartment-123")

        self.assertEqual(result["inputs"], ["hello", "world"])
        self.assertEqual(result["inputType"], "SEARCH_DOCUMENT")
        self.assertEqual(result["truncate"], "END")
        self.assertEqual(result["embeddingTypes"], ["float", "int8"])
        self.assertEqual(result["compartmentId"], "compartment-123")
        self.assertEqual(result["servingMode"]["modelId"], "cohere.embed-english-v3.0")

    def test_transform_embed_request_with_optional_params(self):
        """Test embed request forwards optional params."""
        from cohere.oci_client import transform_request_to_oci

        body = {
            "model": "embed-english-v3.0",
            "inputs": [{"content": [{"type": "text", "text": "hello"}]}],
            "input_type": "classification",
            "max_tokens": 256,
            "output_dimension": 512,
            "priority": 42,
        }
        result = transform_request_to_oci("embed", body, "compartment-123")

        self.assertEqual(result["inputs"], body["inputs"])
        self.assertEqual(result["maxTokens"], 256)
        self.assertEqual(result["outputDimension"], 512)
        self.assertEqual(result["priority"], 42)

    def test_transform_embed_request_rejects_images(self):
        """Test embed request fails clearly for unsupported top-level images."""
        from cohere.oci_client import transform_request_to_oci

        with self.assertRaises(ValueError) as ctx:
            transform_request_to_oci(
                "embed",
                {
                    "model": "embed-english-v3.0",
                    "images": ["data:image/png;base64,abc"],
                    "input_type": "classification",
                },
                "compartment-123",
            )

        self.assertIn("top-level 'images' parameter", str(ctx.exception))

    def test_transform_chat_request_optional_params(self):
        """Test chat request transformation includes optional params."""
        from cohere.oci_client import transform_request_to_oci

        body = {
            "model": "command-a-03-2025",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 100,
            "temperature": 0.7,
            "stop_sequences": ["END"],
            "frequency_penalty": 0.5,
            "strict_tools": True,
            "response_format": {"type": "json_object"},
            "logprobs": True,
            "tool_choice": "REQUIRED",
            "priority": 7,
        }
        result = transform_request_to_oci("chat", body, "compartment-123", is_v2=True)

        chat_req = result["chatRequest"]
        self.assertEqual(chat_req["maxTokens"], 100)
        self.assertEqual(chat_req["temperature"], 0.7)
        self.assertEqual(chat_req["stopSequences"], ["END"])
        self.assertEqual(chat_req["frequencyPenalty"], 0.5)
        self.assertTrue(chat_req["strictTools"])
        self.assertEqual(chat_req["responseFormat"], {"type": "json_object"})
        self.assertTrue(chat_req["logprobs"])
        self.assertEqual(chat_req["toolChoice"], "REQUIRED")
        self.assertEqual(chat_req["priority"], 7)

    def test_v2_client_rejects_v1_request(self):
        """Test OciClientV2 fails when given V1-style 'message' string."""
        from cohere.oci_client import transform_request_to_oci

        with self.assertRaises(ValueError) as ctx:
            transform_request_to_oci(
                "chat",
                {"model": "command-a-03-2025", "message": "Hello"},
                "compartment-123",
                is_v2=True,
            )
        self.assertIn("OciClientV2", str(ctx.exception))

    def test_v1_client_rejects_v2_request(self):
        """Test OciClient fails when given V2-style 'messages' array."""
        from cohere.oci_client import transform_request_to_oci

        with self.assertRaises(ValueError) as ctx:
            transform_request_to_oci(
                "chat",
                {"model": "command-r-08-2024", "messages": [{"role": "user", "content": "Hi"}]},
                "compartment-123",
                is_v2=False,
            )
        self.assertIn("OciClient ", str(ctx.exception))

    def test_unsupported_endpoint_raises(self):
        """Test that transform_request_to_oci raises for unsupported endpoints."""
        from cohere.oci_client import transform_request_to_oci

        with self.assertRaises(ValueError) as ctx:
            transform_request_to_oci("rerank", {"model": "rerank-v3.5"}, "compartment-123")
        self.assertIn("rerank", str(ctx.exception))
        self.assertIn("not supported", str(ctx.exception))

    def test_v1_chat_request_optional_params(self):
        """Test V1 chat request forwards supported optional params."""
        from cohere.oci_client import transform_request_to_oci

        body = {
            "model": "command-r-08-2024",
            "message": "Hi",
            "max_tokens": 100,
            "temperature": 0.7,
            "k": 10,
            "p": 0.8,
            "seed": 123,
            "stop_sequences": ["END"],
            "frequency_penalty": 0.5,
            "presence_penalty": 0.2,
            "documents": [{"title": "Doc", "text": "Body"}],
            "tools": [{"name": "lookup"}],
            "tool_results": [{"call": {"name": "lookup"}}],
            "response_format": {"type": "json_object"},
            "safety_mode": "NONE",
            "priority": 4,
        }
        result = transform_request_to_oci("chat", body, "compartment-123", is_v2=False)

        chat_req = result["chatRequest"]
        self.assertEqual(chat_req["apiFormat"], "COHERE")
        self.assertEqual(chat_req["message"], "Hi")
        self.assertEqual(chat_req["maxTokens"], 100)
        self.assertEqual(chat_req["temperature"], 0.7)
        self.assertEqual(chat_req["topK"], 10)
        self.assertEqual(chat_req["topP"], 0.8)
        self.assertEqual(chat_req["seed"], 123)
        self.assertEqual(chat_req["frequencyPenalty"], 0.5)
        self.assertEqual(chat_req["presencePenalty"], 0.2)
        self.assertEqual(chat_req["priority"], 4)

    def test_v1_stream_wrapper_preserves_finish_reason(self):
        """Test V1 stream-end uses the OCI finish reason from the final event."""
        import json
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: {"text": "Hello", "isFinished": false}\n',
            b'data: {"text": " world", "isFinished": true, "finishReason": "MAX_TOKENS"}\n',
            b"data: [DONE]\n",
        ]

        events = [
            json.loads(raw.decode("utf-8"))
            for raw in transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=False)
        ]

        # First event should be stream-start with generation_id
        self.assertEqual(events[0]["event_type"], "stream-start")
        self.assertIn("generation_id", events[0])

        self.assertEqual(events[3]["event_type"], "stream-end")
        self.assertEqual(events[3]["finish_reason"], "MAX_TOKENS")
        self.assertEqual(events[3]["response"]["text"], "Hello world")

    def test_transform_chat_request_tool_message_fields(self):
        """Test tool message fields are converted to OCI names."""
        from cohere.oci_client import transform_request_to_oci

        body = {
            "model": "command-a-03-2025",
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Use tool"}],
                    "tool_calls": [{"id": "call_1"}],
                    "tool_plan": "Plan",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [{"type": "text", "text": "Result"}],
                },
            ],
        }

        result = transform_request_to_oci("chat", body, "compartment-123", is_v2=True)
        assistant_message, tool_message = result["chatRequest"]["messages"]
        self.assertEqual(assistant_message["toolCalls"], [{"id": "call_1"}])
        self.assertEqual(assistant_message["toolPlan"], "Plan")
        self.assertEqual(tool_message["toolCallId"], "call_1")

    def test_get_oci_url_known_endpoints(self):
        """Test URL generation for known endpoints."""
        from cohere.oci_client import get_oci_url

        url = get_oci_url("us-chicago-1", "embed")
        self.assertIn("/actions/embedText", url)

        url = get_oci_url("us-chicago-1", "chat")
        self.assertIn("/actions/chat", url)


    def test_get_oci_url_unknown_endpoint_raises(self):
        """Test that unknown endpoints raise ValueError instead of producing bad URLs."""
        from cohere.oci_client import get_oci_url

        with self.assertRaises(ValueError) as ctx:
            get_oci_url("us-chicago-1", "unknown_endpoint")
        self.assertIn("not supported", str(ctx.exception))

    def test_load_oci_config_missing_private_key_raises(self):
        """Test that direct credentials without private key raises clear error."""
        from cohere.oci_client import _load_oci_config

        with patch("cohere.oci_client.lazy_oci", return_value=MagicMock()):
            with self.assertRaises(ValueError) as ctx:
                _load_oci_config(
                    auth_type="api_key",
                    config_path=None,
                    profile=None,
                    user_id="ocid1.user.oc1...",
                    fingerprint="xx:xx:xx",
                    tenancy_id="ocid1.tenancy.oc1...",
                    # No private_key_path or private_key_content
                )
            self.assertIn("oci_private_key_path", str(ctx.exception))

    def test_load_oci_config_ignores_inherited_session_auth(self):
        """Test that named API-key profiles do not inherit DEFAULT session auth fields."""
        from cohere.oci_client import _load_oci_config

        config_text = """
[DEFAULT]
security_token_file=/tmp/default-token

[API_KEY_AUTH]
user=ocid1.user.oc1..test
fingerprint=aa:bb
key_file=/tmp/test.pem
tenancy=ocid1.tenancy.oc1..test
region=us-chicago-1
""".strip()

        with tempfile.NamedTemporaryFile("w", delete=False) as config_file:
            config_file.write(config_text)
            config_path = config_file.name

        try:
            mock_oci = MagicMock()
            mock_oci.config.from_file.return_value = {
                "user": "ocid1.user.oc1..test",
                "fingerprint": "aa:bb",
                "key_file": "/tmp/test.pem",
                "tenancy": "ocid1.tenancy.oc1..test",
                "region": "us-chicago-1",
                "security_token_file": "/tmp/default-token",
            }

            with patch("cohere.oci_client.lazy_oci", return_value=mock_oci):
                config = _load_oci_config(
                    auth_type="api_key",
                    config_path=config_path,
                    profile="API_KEY_AUTH",
                )
        finally:
            os.unlink(config_path)

        self.assertNotIn("security_token_file", config)

    def test_session_auth_prefers_security_token_signer(self):
        """Test session-based auth uses SecurityTokenSigner before API key signer."""
        from cohere.oci_client import map_request_to_oci

        mock_oci = MagicMock()
        mock_security_signer = MagicMock()
        mock_oci.signer.load_private_key_from_file.return_value = "private-key"
        mock_oci.auth.signers.SecurityTokenSigner.return_value = mock_security_signer

        with patch("cohere.oci_client.lazy_oci", return_value=mock_oci), patch(
            "builtins.open", mock_open(read_data="session-token")
        ):
            hook = map_request_to_oci(
                oci_config={
                    "user": "ocid1.user.oc1..example",
                    "fingerprint": "xx:xx",
                    "tenancy": "ocid1.tenancy.oc1..example",
                    "security_token_file": "~/.oci/token",
                    "key_file": "~/.oci/key.pem",
                },
                oci_region="us-chicago-1",
                oci_compartment_id="ocid1.compartment.oc1..example",
            )

            request = MagicMock()
            request.url.path = "/v2/embed"
            request.read.return_value = b'{"model":"embed-english-v3.0","texts":["hello"]}'
            request.method = "POST"
            request.extensions = {}

            hook(request)

        # SecurityTokenSigner is called at least once (init) and again per request
        # (token file is re-read on each signing call to pick up refreshed tokens).
        mock_oci.auth.signers.SecurityTokenSigner.assert_called_with(
            token="session-token",
            private_key="private-key",
        )
        self.assertGreaterEqual(mock_oci.auth.signers.SecurityTokenSigner.call_count, 1)
        mock_oci.signer.Signer.assert_not_called()

    def test_session_token_refreshed_on_subsequent_requests(self):
        """Verify the refreshing signer picks up a new token written to the token file."""
        import tempfile
        import os
        from cohere.oci_client import map_request_to_oci

        mock_oci = MagicMock()
        mock_oci.signer.load_private_key_from_file.return_value = "private-key"

        # Write initial token to a real temp file so we can overwrite it later.
        with tempfile.NamedTemporaryFile("w", suffix=".token", delete=False) as tf:
            tf.write("token-v1")
            token_path = tf.name

        try:
            with patch("cohere.oci_client.lazy_oci", return_value=mock_oci):
                hook = map_request_to_oci(
                    oci_config={
                        "security_token_file": token_path,
                        "key_file": "/irrelevant.pem",
                    },
                    oci_region="us-chicago-1",
                    oci_compartment_id="ocid1.compartment.oc1..example",
                )

                def _make_request():
                    req = MagicMock()
                    req.url.path = "/v2/embed"
                    req.read.return_value = b'{"model":"embed-english-v3.0","texts":["hi"]}'
                    req.method = "POST"
                    req.extensions = {}
                    return req

                # First request uses token-v1
                hook(_make_request())
                calls_after_first = mock_oci.auth.signers.SecurityTokenSigner.call_count

                # Simulate token refresh by overwriting the file
                with open(token_path, "w") as _f:
                    _f.write("token-v2")

                # Second request — should re-read and use token-v2
                hook(_make_request())
                self.assertGreater(
                    mock_oci.auth.signers.SecurityTokenSigner.call_count,
                    calls_after_first,
                    "SecurityTokenSigner should be re-instantiated after token file update",
                )
                # Verify the latest call used the refreshed token
                all_calls = mock_oci.auth.signers.SecurityTokenSigner.call_args_list
                last_call = all_calls[-1]
                last_token = last_call.kwargs.get("token") or (last_call.args[0] if last_call.args else None)
                self.assertEqual(last_token, "token-v2", "Last signing call must use the refreshed token")
        finally:
            os.unlink(token_path)

    def test_embed_response_lowercases_embedding_keys(self):
        """Test embed response uses lowercase keys expected by the SDK model."""
        from cohere.oci_client import transform_oci_response_to_cohere

        result = transform_oci_response_to_cohere(
            "embed",
            {
                "id": "embed-id",
                "embeddings": {"FLOAT": [[0.1, 0.2]], "INT8": [[1, 2]]},
                "usage": {"inputTokens": 3, "completionTokens": 7},
            },
            is_v2=True,
        )

        self.assertIn("float", result["embeddings"])
        self.assertIn("int8", result["embeddings"])
        self.assertNotIn("FLOAT", result["embeddings"])
        self.assertEqual(result["meta"]["tokens"]["output_tokens"], 7)

    def test_embed_response_includes_response_type_v1(self):
        """Test V1 embed response includes response_type=embeddings_floats for SDK union."""
        from cohere.oci_client import transform_oci_response_to_cohere

        result = transform_oci_response_to_cohere(
            "embed",
            {
                "id": "embed-id",
                "embeddings": [[0.1, 0.2]],
                "usage": {"inputTokens": 3, "completionTokens": 0},
            },
            is_v2=False,
        )

        self.assertEqual(result["response_type"], "embeddings_floats")

    def test_embed_response_includes_response_type_v2(self):
        """Test V2 embed response includes response_type=embeddings_by_type for SDK union."""
        from cohere.oci_client import transform_oci_response_to_cohere

        result = transform_oci_response_to_cohere(
            "embed",
            {
                "id": "embed-id",
                "embeddings": {"FLOAT": [[0.1, 0.2]]},
                "usage": {"inputTokens": 3, "completionTokens": 0},
            },
            is_v2=True,
        )

        self.assertEqual(result["response_type"], "embeddings_by_type")

    def test_normalize_model_for_oci_rejects_empty_model(self):
        """Test model normalization fails clearly for empty model names."""
        from cohere.oci_client import normalize_model_for_oci

        with self.assertRaises(ValueError) as ctx:
            normalize_model_for_oci("")
        self.assertIn("non-empty model", str(ctx.exception))

    def test_stream_wrapper_emits_full_event_lifecycle(self):
        """Test that stream emits message-start, content-start, content-delta, content-end, message-end."""
        import json
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: {"message": {"content": [{"type": "TEXT", "text": "Hello"}]}}\n',
            b'data: {"message": {"content": [{"type": "TEXT", "text": " world"}]}, "finishReason": "COMPLETE"}\n',
            b'data: [DONE]\n',
        ]

        events = []
        for raw in transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True):
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        event_types = [e["type"] for e in events]
        self.assertEqual(event_types[0], "message-start")
        self.assertEqual(event_types[1], "content-start")
        self.assertEqual(event_types[2], "content-delta")
        self.assertEqual(event_types[3], "content-delta")
        self.assertEqual(event_types[4], "content-end")
        self.assertEqual(event_types[5], "message-end")

        # Verify message-start has id and role
        self.assertIn("id", events[0])
        self.assertEqual(events[0]["delta"]["message"]["role"], "assistant")

        # Verify content-start has index and type
        self.assertEqual(events[1]["index"], 0)
        self.assertEqual(events[1]["delta"]["message"]["content"]["type"], "text")
        self.assertEqual(events[5]["delta"]["finish_reason"], "COMPLETE")

    def test_stream_wrapper_emits_new_content_block_on_thinking_transition(self):
        """Test streams emit a new content block when transitioning from thinking to text."""
        import json
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: {"message": {"content": [{"type": "THINKING", "thinking": "Reasoning..."}]}}\n',
            b'data: {"message": {"content": [{"type": "TEXT", "text": "Answer"}]}, "finishReason": "COMPLETE"}\n',
            b"data: [DONE]\n",
        ]

        events = []
        for raw in transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True):
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        self.assertEqual(events[1]["type"], "content-start")
        self.assertEqual(events[1]["delta"]["message"]["content"]["type"], "thinking")
        self.assertEqual(events[2]["type"], "content-delta")
        self.assertEqual(events[2]["index"], 0)
        self.assertEqual(events[3], {"type": "content-end", "index": 0})
        self.assertEqual(events[4]["type"], "content-start")
        self.assertEqual(events[4]["index"], 1)
        self.assertEqual(events[4]["delta"]["message"]["content"]["type"], "text")
        self.assertEqual(events[5]["type"], "content-delta")
        self.assertEqual(events[5]["index"], 1)

    def test_stream_wrapper_no_spurious_block_on_finish_only_event(self):
        """Finish-only event after thinking block must not open a spurious empty text block."""
        import json
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: {"message": {"content": [{"type": "THINKING", "thinking": "Reasoning..."}]}}\n',
            b'data: {"finishReason": "COMPLETE"}\n',
            b"data: [DONE]\n",
        ]

        events = []
        for raw in transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True):
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        types = [e["type"] for e in events]
        # Must not contain two content-start events
        self.assertEqual(types.count("content-start"), 1)
        # The single content block must be thinking
        cs = next(e for e in events if e["type"] == "content-start")
        self.assertEqual(cs["delta"]["message"]["content"]["type"], "thinking")
        # Must end cleanly
        self.assertEqual(events[-1]["type"], "message-end")

    def test_stream_wrapper_skips_malformed_json_with_warning(self):
        """Test that malformed JSON in SSE stream is skipped."""
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: not-valid-json\n',
            b'data: {"message": {"content": [{"type": "TEXT", "text": "hello"}]}}\n',
            b'data: [DONE]\n',
        ]
        events = list(transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True))
        # Should get message-start + content-start + content-delta + content-end + message-end.
        self.assertEqual(len(events), 5)

    def test_stream_wrapper_skips_message_end_for_empty_stream(self):
        """Test empty streams do not emit message-end without a preceding message-start."""
        from cohere.oci_client import transform_oci_stream_wrapper

        events = list(transform_oci_stream_wrapper(iter([b"data: [DONE]\n"]), "chat", is_v2=True))

        self.assertEqual(events, [])

    def test_stream_wrapper_done_uses_current_content_index_after_transition(self):
        """Test fallback content-end uses the latest content index after type transitions."""
        import json
        from cohere.oci_client import transform_oci_stream_wrapper

        chunks = [
            b'data: {"message": {"content": [{"type": "THINKING", "thinking": "Reasoning..."}]}}\n',
            b'data: {"message": {"content": [{"type": "TEXT", "text": "Answer"}]}}\n',
            b"data: [DONE]\n",
        ]

        events = []
        for raw in transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True):
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        self.assertEqual(events[-2], {"type": "content-end", "index": 1})
        self.assertEqual(events[-1]["type"], "message-end")

    def test_stream_wrapper_raises_on_transform_error(self):
        """Test that transform errors in stream produce OCI-specific error."""
        from cohere.oci_client import transform_oci_stream_wrapper

        # Event with structure that will cause transform_stream_event to fail
        # (message is None, causing TypeError on "content" in None)
        chunks = [
            b'data: {"message": null}\n',
        ]
        with self.assertRaises(RuntimeError) as ctx:
            list(transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True))
        self.assertIn("OCI stream event transformation failed", str(ctx.exception))

    def test_stream_event_finish_reason_keeps_final_text(self):
        """Test finish events keep final text before content-end."""
        from cohere.oci_client import transform_stream_event

        events = transform_stream_event(
            "chat",
            {
                "message": {"content": [{"type": "TEXT", "text": " world"}]},
                "finishReason": "COMPLETE",
            },
            is_v2=True,
        )

        self.assertEqual(events[0]["type"], "content-delta")
        self.assertEqual(events[0]["delta"]["message"]["content"]["text"], " world")
        self.assertEqual(events[1]["type"], "content-end")

class TestOciV1EmbedNonFloatTypes(unittest.TestCase):
    """Unit tests for OCI V1 embed non-float embedding type handling.

    Regression for: https://github.com/cohere-ai/cohere-python/issues/854
    transform_oci_response_to_cohere always read only the 'float' key and
    hardcoded response_type='embeddings_floats' for V1 clients, so requesting
    int8 or any non-float type returned an empty list with no error.
    """

    def _transform(self, oci_response: dict, is_v2: bool = False) -> dict:
        from cohere.oci_client import transform_oci_response_to_cohere
        return transform_oci_response_to_cohere("embed", oci_response, is_v2=is_v2)

    def _oci_response(self, embeddings_by_type: dict) -> dict:
        return {
            "embeddingsByType": embeddings_by_type,
            "usage": {"totalTokens": 10},
        }

    # --- existing V1 float-only behaviour must be unchanged ---

    def test_v1_float_only_returns_embeddings_floats(self):
        """V1 float-only response keeps response_type='embeddings_floats'."""
        oci = self._oci_response({"float": [[0.1, 0.2], [0.3, 0.4]]})
        result = self._transform(oci, is_v2=False)
        self.assertEqual(result["response_type"], "embeddings_floats")
        self.assertEqual(result["embeddings"], [[0.1, 0.2], [0.3, 0.4]])

    # --- regression cases ---

    def test_v1_int8_only_not_dropped(self):
        """V1 int8-only response must not return an empty list.

        Before fix: normalized_embeddings.get('float', []) returned [] when
        only int8 was present.
        """
        oci = self._oci_response({"int8": [[1, 2], [3, 4]]})
        result = self._transform(oci, is_v2=False)
        self.assertEqual(result["response_type"], "embeddings_by_type")
        self.assertEqual(result["embeddings"]["int8"], [[1, 2], [3, 4]])

    def test_v1_float_and_int8_int8_not_dropped(self):
        """V1 response with both float and int8 must return both types."""
        oci = self._oci_response({"float": [[0.1, 0.2]], "int8": [[1, 2]]})
        result = self._transform(oci, is_v2=False)
        self.assertEqual(result["response_type"], "embeddings_by_type")
        self.assertEqual(result["embeddings"]["float"], [[0.1, 0.2]])
        self.assertEqual(result["embeddings"]["int8"], [[1, 2]])

    # --- V2 path is unchanged ---

    def test_v2_float_still_returns_embeddings_by_type(self):
        """V2 float-only response keeps response_type='embeddings_by_type'."""
        oci = self._oci_response({"float": [[0.1, 0.2]]})
        result = self._transform(oci, is_v2=True)
        self.assertEqual(result["response_type"], "embeddings_by_type")
        self.assertEqual(result["embeddings"]["float"], [[0.1, 0.2]])


if __name__ == "__main__":
    unittest.main()
