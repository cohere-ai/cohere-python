"""Regression tests for OciClient V1 embed types, V2 streaming EOF/toolCalls, and signer caching (#867)."""

import json
import os
import tempfile
import threading
from unittest.mock import MagicMock, patch

from cohere.oci_client import (
    map_request_to_oci,
    transform_oci_response_to_cohere,
    transform_oci_stream_wrapper,
    transform_stream_event,
)


def test_v1_embed_preserves_embeddings_by_type() -> None:
    oci_resp = {
        "id": "emb-1",
        "embeddingsByType": {
            "float": [[0.1, 0.2]],
            "int8": [[1, 2]],
            "binary": [[-1, 1]],
        },
        "usage": {"inputTokens": 4},
    }

    result = transform_oci_response_to_cohere("embed", oci_resp, is_v2=False)
    assert result["response_type"] == "embeddings_by_type"
    assert result["embeddings"]["float"] == [[0.1, 0.2]]
    assert result["embeddings"]["int8"] == [[1, 2]]
    assert result["embeddings"]["binary"] == [[-1, 1]]


def test_v1_embed_plain_float_list_stays_embeddings_floats() -> None:
    oci_resp = {
        "id": "emb-2",
        "embeddings": [[0.1, 0.2]],
    }
    result = transform_oci_response_to_cohere("embed", oci_resp, is_v2=False)
    assert result["response_type"] == "embeddings_floats"
    assert result["embeddings"] == [[0.1, 0.2]]


def test_v2_stream_emits_closing_events_on_premature_eof() -> None:
    chunk = b'data: {"message": {"content": [{"type": "TEXT", "text": "hello"}]}}\n\n'
    out = b"".join(transform_oci_stream_wrapper(iter([chunk]), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    event_types = [e["type"] for e in events]

    assert event_types == ["message-start", "content-start", "content-delta", "content-end", "message-end"]


def test_v2_stream_transforms_tool_calls_and_multiple_content_items() -> None:
    oci_event = {
        "message": {
            "content": [
                {"type": "TEXT", "text": "Part 1"},
                {"type": "TEXT", "text": "Part 2"},
            ],
            "toolCalls": [
                {
                    "id": "call-1",
                    "type": "FUNCTION",
                    "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                }
            ],
        }
    }
    events = transform_stream_event("chat", oci_event, is_v2=True)
    assert isinstance(events, list)
    types = [e["type"] for e in events]
    assert types == ["content-delta", "content-delta", "tool-call-start", "tool-call-end"]
    assert events[2]["delta"]["message"]["tool_calls"]["type"] == "function"
    assert events[2]["delta"]["message"]["tool_calls"]["function"]["name"] == "get_weather"


def test_refreshing_security_token_signer_caches_by_stat_and_is_thread_safe() -> None:
    with tempfile.NamedTemporaryFile("w", delete=False) as tf, tempfile.NamedTemporaryFile("w", delete=False) as kf:
        tf.write("token-v1")
        token_path = tf.name
        kf.write("fake-key")
        key_path = kf.name

    try:
        mock_oci = MagicMock()
        mock_oci.signer.load_private_key_from_file.return_value = "privkey"
        created_signers = []

        def make_signer(token: str, private_key: str) -> MagicMock:
            s = MagicMock()
            s.token = token
            created_signers.append(s)
            return s

        mock_oci.auth.signers.SecurityTokenSigner.side_effect = make_signer

        with patch("cohere.oci_client.lazy_oci", return_value=mock_oci):
            hook = map_request_to_oci(
                oci_config={"security_token_file": token_path, "key_file": key_path},
                oci_region="us-chicago-1",
                oci_compartment_id="ocid1.compartment.oc1..test",
                is_v2_client=True,
            )
            # Extract signer from closure
            signer = next(
                c.cell_contents
                for c in (hook.__closure__ or ())
                if hasattr(c.cell_contents, "_refresh")
            )
            assert len(created_signers) == 1

            # Concurrent accesses without file change should reuse the cached signer
            errors = []

            def worker() -> None:
                try:
                    for _ in range(20):
                        assert signer.token == "token-v1"
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            assert len(created_signers) == 1

            # Updating token file content (changing size/mtime) triggers reload
            with open(token_path, "w") as f:
                f.write("token-v2-updated")
            assert signer.token == "token-v2-updated"
            assert len(created_signers) == 2
    finally:
        os.unlink(token_path)
        os.unlink(key_path)
