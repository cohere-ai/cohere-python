"""SDK-level transport exceptions wrapping underlying httpx errors."""

import typing

import httpx


class APIConnectionError(httpx.TransportError):
    """Raised when a request fails at the transport layer before receiving a valid HTTP response
    (e.g. DNS failure, refused connection, disconnect, or protocol error).

    Subclasses ``httpx.TransportError`` (and therefore ``httpx.RequestError``) for backwards
    compatibility with callers catching raw ``httpx`` errors. The original transport exception
    is preserved on ``__cause__``.
    """

    def __init__(
        self,
        message: str = "Connection error.",
        *,
        request: typing.Optional[httpx.Request] = None,
    ) -> None:
        super().__init__(message, request=request)


class APITimeoutError(APIConnectionError, httpx.TimeoutException):
    """Raised when a request times out before completing.

    Subclasses both ``APIConnectionError`` and ``httpx.TimeoutException`` so existing handlers
    catching ``APIConnectionError``, ``httpx.TimeoutException``, ``httpx.TransportError``, or
    ``httpx.RequestError`` continue to work. The original timeout exception is preserved on
    ``__cause__``.
    """

    def __init__(
        self,
        message: str = "Request timed out.",
        *,
        request: typing.Optional[httpx.Request] = None,
    ) -> None:
        APIConnectionError.__init__(self, message, request=request)


def wrap_httpx_exception(exc: httpx.TransportError) -> APIConnectionError:
    """Wrap an ``httpx.TransportError`` in ``APITimeoutError`` or ``APIConnectionError``."""
    if isinstance(exc, APIConnectionError):
        return exc

    request: typing.Optional[httpx.Request] = getattr(exc, "_request", None)
    message = str(exc) or exc.__class__.__name__

    if isinstance(exc, httpx.TimeoutException):
        return APITimeoutError(message, request=request)
    return APIConnectionError(message, request=request)
