"""The API error type and the uniform JSON error envelope.

Status contract: 400 for anything wrong with the input (fields, file, URL, empty extraction),
404 for an unknown document, 409 for a document that already has embeddings or is processing,
500 for every processing or upstream failure (OpenAI, MongoDB, ClamAV, a file server's 5xx).
"""

from typing import Any

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse


class AppError(HTTPException):
    """An error with a stable machine-readable `code`, rendered as the error envelope.

    It subclasses Starlette's HTTPException because FastAPI re-raises those untouched when
    they surface while the request body is parsed; the body-size guard relies on that.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code, detail=message, headers=headers)
        self.code = code
        self.details = details


class UpstreamUnavailableError(AppError):
    """OpenAI failed after SDK retries, returned unusable output, or has no key configured."""

    def __init__(self) -> None:
        super().__init__(500, "upstream_unavailable", "The AI service is unavailable; retry shortly.")


def error_response(
    request_id: str,
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """The uniform envelope. It sets X-Request-ID itself for responses sent outside the middleware."""
    body = {"error": {"code": code, "message": message, "request_id": request_id, "details": details}}
    return JSONResponse(body, status_code=status_code, headers={**(headers or {}), "X-Request-ID": request_id})
