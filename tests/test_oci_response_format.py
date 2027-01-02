"""Exercise OCI structured-output requests through the public chat clients."""

import json
from copy import deepcopy
from unittest.mock import MagicMock, patch

import httpx
import pytest

from cohere import OciClient, OciClientV2


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("is_v2", [False, True], ids=["v1", "v2"])
@pytest.mark.parametrize(
    "format_type, with_schema",
    [("json_object", True), ("json_object", False), ("text", False)],
)
def test_oci_chat_response_format(is_v2, format_type, with_schema, stream):
    # OCI's CohereResponseFormat discriminator is JSON_OBJECT or TEXT.
    # Cohere v2's json_schema translates to OCI's schema, without rewriting
    # properties inside the user's JSON Schema.
    schema = {
        "type": "object",
        "properties": {"first_name": {"type": "string"}},
        "required": ["first_name"],
    }
    response_format = {"type": format_type}
    expected = {"type": format_type.upper()}
    if with_schema:
        response_format["json_schema" if is_v2 else "schema"] = schema
        expected["schema"] = schema
    original = deepcopy(response_format)

    recorded_requests = []

    def handle(request):
        recorded_requests.append(json.loads(request.content))
        if stream:
            event = (
                {"message": {"role": "ASSISTANT", "content": [{"type": "TEXT", "text": "{}"}]}}
                if is_v2
                else {"text": "{}", "isFinished": False}
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=httpx.ByteStream(
                    f'data: {json.dumps(event)}\n\ndata: {{"finishReason": "COMPLETE"}}\n\n'.encode()
                ),
            )
        return httpx.Response(
            200,
            json={
                "chatResponse": {
                    "id": "chat-id",
                    "message": {"role": "ASSISTANT", "content": [{"type": "TEXT", "text": "{}"}]},
                    "text": "{}",
                    "finishReason": "COMPLETE",
                },
            },
        )

    # Substitute only authentication and the transport; retain the same
    # request / response hooks as the normal OCI clients.
    httpx_client = httpx.Client
    with (
        patch("cohere.oci_client._load_oci_config", return_value={"signer": MagicMock()}),
        patch("cohere.oci_client.lazy_oci"),
        patch(
            "cohere.oci_client.httpx.Client",
            side_effect=lambda **kwargs: httpx_client(transport=httpx.MockTransport(handle), **kwargs),
        ),
    ):
        client_cls = OciClientV2 if is_v2 else OciClient
        with client_cls(oci_region="us-chicago-1", oci_compartment_id="test-compartment") as client:
            args = (
                {"messages": [{"role": "user", "content": "Return a JSON object."}]}
                if is_v2
                else {"message": "Return a JSON object."}
            )
            model = "command-a-03-2025" if is_v2 else "command-r-08-2024"
            if stream:
                assert list(client.chat_stream(model=model, response_format=response_format, **args))
            else:
                assert client.chat(model=model, response_format=response_format, **args) is not None

    assert len(recorded_requests) == 1
    assert recorded_requests[0]["chatRequest"]["responseFormat"] == expected
    assert response_format == original
