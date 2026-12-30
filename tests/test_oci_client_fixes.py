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


def test_v2_stream_emits_error_closing_events_on_premature_eof() -> None:
    chunk = b'data: {"message": {"content": [{"type": "TEXT", "text": "hello"}]}}\n\n'
    out = b"".join(transform_oci_stream_wrapper(iter([chunk]), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    event_types = [e["type"] for e in events]

    assert event_types == ["message-start", "content-start", "content-delta", "content-end", "message-end"]
    assert events[-1]["delta"]["finish_reason"] == "ERROR"


def test_v2_stream_transforms_parallel_tool_calls_with_deltas_and_closes_content_first() -> None:
    chunks = [
        b'data: {"message": {"content": [{"type": "TEXT", "text": "Checking..."}]}}\n\n',
        (
            b'data: {"message": {"toolCalls": ['
            b'{"id": "c1", "type": "FUNCTION", "function": {"name": "fn1", "arguments": "{\\"a\\":1}"}},'
            b'{"id": "c2", "type": "FUNCTION", "function": {"name": "fn2", "arguments": "{\\"b\\":2}"}}'
            b']}, "finishReason": "COMPLETE"}\n\n'
        ),
    ]
    out = b"".join(transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    types = [e["type"] for e in events]

    assert types == [
        "message-start",
        "content-start",
        "content-delta",
        "content-end",
        "tool-call-start",
        "tool-call-delta",
        "tool-call-end",
        "tool-call-start",
        "tool-call-delta",
        "tool-call-end",
        "message-end",
    ]
    # Parallel tool calls keep distinct indices (0 and 1)
    assert events[4]["index"] == 0
    assert events[5]["index"] == 0
    assert events[5]["delta"]["message"]["tool_calls"]["function"]["arguments"] == '{"a":1}'
    assert events[7]["index"] == 1
    assert events[8]["index"] == 1
    assert events[8]["delta"]["message"]["tool_calls"]["function"]["arguments"] == '{"b":2}'


def test_v2_stream_mixed_thinking_and_text_in_single_event_uses_distinct_blocks() -> None:
    chunk = (
        b'data: {"message": {"content": ['
        b'{"type": "THINKING", "thinking": "hmm"},'
        b'{"type": "TEXT", "text": "answer"}'
        b']}, "finishReason": "COMPLETE"}\n\n'
    )
    out = b"".join(transform_oci_stream_wrapper(iter([chunk]), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    types_and_idx = [(e["type"], e.get("index")) for e in events]

    assert types_and_idx == [
        ("message-start", None),
        ("content-start", 0),
        ("content-delta", 0),
        ("content-end", 0),
        ("content-start", 1),
        ("content-delta", 1),
        ("content-end", 1),
        ("message-end", None),
    ]


def test_v2_stream_tool_only_with_finish_reason_skips_empty_content_block() -> None:
    chunk = (
        b'data: {"message": {"toolCalls": ['
        b'{"id": "c1", "type": "FUNCTION", "function": {"name": "fn1", "arguments": "{}"}}'
        b']}, "finishReason": "COMPLETE"}\n\n'
    )
    out = b"".join(transform_oci_stream_wrapper(iter([chunk]), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    types = [e["type"] for e in events]

    assert types == ["message-start", "tool-call-start", "tool-call-delta", "tool-call-end", "message-end"]


def test_v2_stream_resumed_same_type_content_after_tool_call_reopens_content_block() -> None:
    chunks = [
        b'data: {"message": {"content": [{"type": "TEXT", "text": "before"}]}}\n\n',
        b'data: {"message": {"toolCalls": [{"id": "c1", "type": "FUNCTION", "function": {"name": "fn1", "arguments": "{}"}}]}}\n\n',
        b'data: {"message": {"content": [{"type": "TEXT", "text": "after"}]}, "finishReason": "COMPLETE"}\n\n',
    ]
    out = b"".join(transform_oci_stream_wrapper(iter(chunks), "chat", is_v2=True)).decode("utf-8")
    events = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("data: ")]
    types_and_idx = [(e["type"], e.get("index")) for e in events]

    assert types_and_idx == [
        ("message-start", None),
        ("content-start", 0),
        ("content-delta", 0),
        ("content-end", 0),
        ("tool-call-start", 0),
        ("tool-call-delta", 0),
        ("tool-call-end", 0),
        ("content-start", 1),
        ("content-delta", 1),
        ("content-end", 1),
        ("message-end", None),
    ]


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
