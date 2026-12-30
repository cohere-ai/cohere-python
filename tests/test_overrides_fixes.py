"""Regression tests for overrides.py idempotency, Pydantic v2 model_validate, and metadata alias safety (#868)."""

from typing import Annotated

import pydantic

from cohere import ToolCallV2, ToolCallV2Function
from cohere.overrides import (
    allow_access_to_aliases,
    get_aliases_or_field,
    make_tool_call_v2_id_optional,
    run_overrides,
)


def test_run_overrides_is_idempotent_for_tool_call_v2() -> None:
    init_before = ToolCallV2.__init__
    run_overrides()
    run_overrides()
    make_tool_call_v2_id_optional(ToolCallV2)
    assert ToolCallV2.__init__ is init_before


def test_tool_call_v2_optional_id_in_init_and_model_validate() -> None:
    from cohere import AssistantChatMessageV2, AssistantMessage

    tc1 = ToolCallV2(type="function", function=ToolCallV2Function(name="fn", arguments="{}"))  # type: ignore[call-arg]
    tc2 = ToolCallV2.model_validate({"type": "function", "function": {"name": "fn", "arguments": "{}"}})
    tc3 = ToolCallV2.model_validate(
        {"id": "explicit-id", "type": "function", "function": {"name": "fn", "arguments": "{}"}}
    )

    assert tc1.id
    assert tc2.id
    assert tc1.id != tc2.id
    assert tc3.id == "explicit-id"
    # Generated id must be included in model_fields_set and exclude_unset=True dumps
    assert "id" in tc1.model_fields_set
    assert "id" in tc2.model_dump(exclude_unset=True)

    # Nested validation in parent models must also accept omitted id
    msg = AssistantMessage.model_validate(
        {"tool_calls": [{"type": "function", "function": {"name": "fn", "arguments": "{}"}}]}
    )
    assert msg.tool_calls and msg.tool_calls[0].id
    msg_v2 = AssistantChatMessageV2.model_validate(
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "fn", "arguments": "{}"}}]}
    )
    assert msg_v2.tool_calls and msg_v2.tool_calls[0].id


def test_metadata_without_alias_attribute_does_not_raise() -> None:
    class _Constraint:
        pass

    class SampleModel(pydantic.BaseModel):
        count: Annotated[int, _Constraint()] = 1

    m = SampleModel(count=5)
    assert get_aliases_or_field(m) == ["count"]
    assert allow_access_to_aliases(m, "count") == 5  # type: ignore[arg-type]
