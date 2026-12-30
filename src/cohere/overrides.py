import typing
import uuid

from . import EmbedByTypeResponseEmbeddings
from .core.pydantic_utilities import IS_PYDANTIC_V2, Model, _get_model_fields


def _extract_field_alias(field_info: typing.Any) -> typing.Optional[str]:
    alias = getattr(field_info, "alias", None)
    if alias:
        return str(alias)
    metadata = getattr(field_info, "metadata", None) or ()
    for meta in metadata:
        meta_alias = getattr(meta, "alias", None)
        if meta_alias:
            return str(meta_alias)
    return None


def get_fields(obj) -> typing.List[str]:
    return [str(x) for x in _get_model_fields(obj).keys()]


def get_aliases_or_field(obj) -> typing.List[str]:
    return [
        _extract_field_alias(field_info) or field_name
        for field_name, field_info
        in _get_model_fields(obj).items()
    ]


def get_aliases_and_fields(obj):
    # merge and dedup get_fields(obj), get_aliases_or_field(obj)
    return list(set(get_fields(obj) + get_aliases_or_field(obj)))


def allow_access_to_aliases(self: typing.Type["Model"], name):
    for field_name, field_info in _get_model_fields(self).items():
        alias = _extract_field_alias(field_info)
        if alias == name or field_name == name:
            return getattr(self, field_name)
    raise AttributeError(
        f"'{type(self).__name__}' object has no attribute '{name}'")


def make_tool_call_v2_id_optional(cls):
    """
    Override ToolCallV2 to make the 'id' field optional with a default UUID.
    This ensures backward compatibility with code that doesn't provide an id.

    Idempotent: calling multiple times will not stack wrapper layers.
    """
    if getattr(cls, "_optional_id_patched", False):
        return cls

    # In Pydantic v2, attach a before-validator that injects a default UUID into input dicts
    # so `id` is present in `model_fields_set` (preserved by exclude_unset=True) and works across
    # __init__, model_validate(), and nested parent models after rebuilding them.
    if IS_PYDANTIC_V2 and hasattr(cls, "__pydantic_decorators__"):
        from pydantic._internal._decorators import Decorator, ModelValidatorDecoratorInfo

        def _inject_default_id(_cls: typing.Any, data: typing.Any) -> typing.Any:
            if isinstance(data, dict) and "id" not in data:
                return {**data, "id": str(uuid.uuid4())}
            return data

        cls._inject_default_id = classmethod(_inject_default_id)
        cls.__pydantic_decorators__.model_validators["_inject_default_id"] = Decorator.build(
            cls,
            cls_var_name="_inject_default_id",
            shim=None,
            info=ModelValidatorDecoratorInfo(mode="before"),
        )
        cls.model_rebuild(force=True)

        # Rebuild parent models that embed ToolCallV2 so their nested validators pick up the updated schema.
        from . import (
            AssistantChatMessageV2,
            AssistantMessage,
            AssistantMessageResponse,
            V2ChatResponse,
        )

        for parent_cls in (AssistantMessage, AssistantChatMessageV2, AssistantMessageResponse, V2ChatResponse):
            if hasattr(parent_cls, "model_rebuild"):
                parent_cls.model_rebuild(force=True)
    else:
        # Store the original __init__ method
        original_init = cls.__init__

        def patched_init(self, /, **data):
            """Patched __init__ that injects default id if not provided."""
            if "id" not in data:
                data["id"] = str(uuid.uuid4())
            original_init(self, **data)

        cls.__init__ = patched_init

    cls._optional_id_patched = True
    return cls


def omit_authorization_header_when_api_key_is_empty() -> None:
    """
    Do not send an `Authorization` header when the client is created with an empty API key.

    This allows pointing the client at a proxy or a self-hosted deployment that performs its own
    authentication, e.g. `cohere.Client(api_key="")`.
    """
    from .core.client_wrapper import AsyncClientWrapper, BaseClientWrapper

    if getattr(BaseClientWrapper, "_omits_empty_authorization", False):
        return

    get_headers = BaseClientWrapper.get_headers
    async_get_headers = AsyncClientWrapper.async_get_headers

    # Forward all arguments: newer generators call e.g. get_headers(include_token=...).
    def patched_get_headers(self: BaseClientWrapper, *args: typing.Any, **kwargs: typing.Any) -> typing.Dict[str, str]:
        headers = get_headers(self, *args, **kwargs)
        # Inspect the header that get_headers() already built rather than calling _get_token()
        # again: for the callable `api_key` form that would invoke the supplier twice per request,
        # and a supplier whose value changes between the two calls would produce the wrong header.
        if headers.get("Authorization") == "Bearer ":
            headers.pop("Authorization", None)
        return headers

    async def patched_async_get_headers(
        self: AsyncClientWrapper, *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Dict[str, str]:
        headers = await async_get_headers(self, *args, **kwargs)
        if headers.get("Authorization") == "Bearer ":
            headers.pop("Authorization", None)
        return headers

    BaseClientWrapper.get_headers = patched_get_headers  # type: ignore[method-assign]
    AsyncClientWrapper.async_get_headers = patched_async_get_headers  # type: ignore[method-assign]
    BaseClientWrapper._omits_empty_authorization = True  # type: ignore[attr-defined]


def run_overrides():
    """
        These are overrides to allow us to make changes to generated code without touching the generated files themselves.
        Should be used judiciously!
    """

    # Override to skip the Authorization header entirely when an empty api_key is passed
    omit_authorization_header_when_api_key_is_empty()

    # Override to allow access to aliases in EmbedByTypeResponseEmbeddings eg embeddings.float rather than embeddings.float_
    setattr(EmbedByTypeResponseEmbeddings, "__getattr__", allow_access_to_aliases)

    # Import ToolCallV2 lazily to avoid circular dependency issues
    from . import ToolCallV2

    # Override ToolCallV2 to make id field optional with default UUID
    make_tool_call_v2_id_optional(ToolCallV2)


# Run overrides immediately at module import time to ensure they're applied
# before any code tries to use the modified classes
run_overrides()
