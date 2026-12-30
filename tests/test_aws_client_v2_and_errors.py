"""Regression tests for AwsClientV2 response parsing and AWS error handling (#866)."""

import base64
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from cohere.aws_client import map_request_to_bedrock, map_response_from_bedrock, stream_generator


def test_map_response_bypasses_non_2xx_errors() -> None:
    hook = map_response_from_bedrock(is_v2=True)
    req = httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/invoke")
    req.extensions["endpoint"] = "chat"
    resp = httpx.Response(
        status_code=403,
        content=b'{"message": "Access denied"}',
        request=req,
    )

    # Should not crash on missing content-type or error payload
    hook(resp)
    assert resp.status_code == 403
    assert resp.json() == {"message": "Access denied"}


def test_map_response_v2_chat_preserves_v2_schema() -> None:
    hook = map_response_from_bedrock(is_v2=True)
    req = httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/invoke")
    req.extensions["endpoint"] = "chat"
    payload = {
        "id": "resp-123",
        "finish_reason": "COMPLETE",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello from V2"}],
        },
    }
    resp = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json", "X-Amzn-Bedrock-Input-Token-Count": "5", "X-Amzn-Bedrock-Output-Token-Count": "3"},
        content=json.dumps(payload).encode("utf-8"),
        request=req,
    )

    hook(resp)
    parsed = json.loads(resp.read())
    assert parsed["id"] == "resp-123"
    assert parsed["message"]["content"][0]["text"] == "Hello from V2"


def test_stream_generator_v2_chat_emits_sse_events() -> None:
    event_payload = {
        "type": "content-delta",
        "index": 0,
        "delta": {"message": {"content": {"text": "hi"}}},
    }
    b64 = base64.b64encode(json.dumps(event_payload).encode("utf-8")).decode("utf-8")
    raw_line = json.dumps({"bytes": b64}).encode("utf-8") + b"\n"
    resp = httpx.Response(status_code=200, content=raw_line)

    chunks = list(stream_generator(resp, "chat", is_v2=True))
    assert len(chunks) == 1
    assert chunks[0].startswith(b"data: ")
    data = json.loads(chunks[0][len(b"data: ") :].decode("utf-8"))
    assert data["type"] == "content-delta"
    assert data["delta"]["message"]["content"]["text"] == "hi"


def test_map_response_v2_stream_rewrites_content_type_to_event_stream() -> None:
    hook = map_response_from_bedrock(is_v2=True)
    req = httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/invoke-with-response-stream")
    req.extensions["endpoint"] = "chat"
    resp = httpx.Response(
        status_code=200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
        content=b"",
        request=req,
    )

    hook(resp)
    assert resp.headers["content-type"] == "text/event-stream"


def test_stream_generator_v2_unknown_event_does_not_abort_stream() -> None:
    unknown_event = {"type": "future-unknown-event", "payload": {"x": 1}}
    b64 = base64.b64encode(json.dumps(unknown_event).encode("utf-8")).decode("utf-8")
    raw_line = json.dumps({"bytes": b64}).encode("utf-8") + b"\n"
    resp = httpx.Response(status_code=200, content=raw_line)

    chunks = list(stream_generator(resp, "chat", is_v2=True))
    assert len(chunks) == 1
    data = json.loads(chunks[0][len(b"data: ") :].decode("utf-8"))
    assert data == unknown_event


def test_map_request_handles_missing_connection_header_and_missing_model() -> None:
    mock_botocore = MagicMock()
    mock_req = MagicMock()
    mock_req.prepare.return_value = MagicMock(headers={"host": "bedrock-runtime.us-east-1.amazonaws.com"})
    mock_botocore.awsrequest.AWSRequest.return_value = mock_req
    mock_botocore.auth.SigV4Auth.return_value = MagicMock()

    mock_boto3 = MagicMock()
    mock_session = MagicMock()
    mock_session.region_name = "us-east-1"
    mock_session.get_credentials.return_value = MagicMock()
    mock_boto3.Session.return_value = mock_session

    with patch("cohere.aws_client.lazy_botocore", return_value=mock_botocore), patch(
        "cohere.aws_client.lazy_boto3", return_value=mock_boto3
    ):
        hook = map_request_to_bedrock(service="bedrock", aws_region="us-east-1")

        # No "connection" header should not raise KeyError
        req_ok = httpx.Request(
            method="POST",
            url="https://api.cohere.com/v2/chat",
            json={"model": "cohere.command-a-03-2025", "messages": []},
        )
        hook(req_ok)
        assert req_ok.extensions["endpoint"] == "chat"

        # Missing "model" should raise ValueError rather than KeyError
        req_no_model = httpx.Request(
            method="POST",
            url="https://api.cohere.com/v2/chat",
            json={"messages": []},
        )
        with pytest.raises(ValueError, match="model"):
            hook(req_no_model)
