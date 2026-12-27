"""Errors in the format of Open Responses, instead of FastAPI's {"detail": ...}."""

from collections.abc import Callable, Coroutine
from typing import Any

import anthropic
import openai
from fastapi import HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from httpx import ConnectError, ConnectTimeout

from core.logging import get_logger
from tools.mcp_tools import MCPUnavailableError

from .models import ErrorDetail, ErrorRead

log = get_logger()

_ERROR_TYPES = {
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_429_TOO_MANY_REQUESTS: "too_many_requests",
}


class OpenResponsesError(Exception):
    """An error to return to the client."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        type_: str | None = None,
        code: str | None = None,
        param: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.detail = ErrorDetail(
            type=type_ or _error_type(status_code),
            code=code,
            message=message,
            param=param,
        )


class OpenResponsesRoute(APIRoute):
    """Route that returns every error, including those of its dependencies and of
    request validation, in the format of Open Responses."""

    def get_route_handler(
        self,
    ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def error_handler(request: Request) -> Response:
            try:
                return await handler(request)
            except Exception as e:
                error = to_open_responses_error(e)
                headers = e.headers if isinstance(e, HTTPException) else None
                return JSONResponse(
                    status_code=error.status_code,
                    content=ErrorRead(error=error.detail).model_dump(mode="json"),
                    headers=headers,
                )

        return error_handler


def _error_type(status_code: int) -> str:
    if status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        return "server_error"
    return _ERROR_TYPES.get(status_code, "invalid_request")


def _from_validation_error(e: RequestValidationError) -> OpenResponsesError:
    error = e.errors()[0]
    # Without the leading "body"
    location = ".".join(str(part) for part in error["loc"][1:])
    return OpenResponsesError(
        message=f"{location}: {error['msg']}" if location else error["msg"],
        param=location or None,
    )


def to_open_responses_error(e: Exception) -> OpenResponsesError:
    """Returns the error to report for any exception, logging unexpected ones."""
    match e:
        case OpenResponsesError():
            return e
        case RequestValidationError():
            return _from_validation_error(e)
        case HTTPException():
            return OpenResponsesError(message=str(e.detail), status_code=e.status_code)
        case MCPUnavailableError():
            return OpenResponsesError(
                message=str(e), status_code=status.HTTP_502_BAD_GATEWAY
            )
        case (
            ConnectError()
            | ConnectTimeout()
            | openai.APIConnectionError()
            | anthropic.APIConnectionError()
        ):
            return OpenResponsesError(
                message="Unable to connect to Provider",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        case openai.APIError() | anthropic.APIError():
            log.exception(e)
            return OpenResponsesError(
                message="The Provider returned an error",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                type_="model_error",
            )
        case _:
            log.exception(e)
            return OpenResponsesError(
                message="Agent run failed unexpectedly",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
