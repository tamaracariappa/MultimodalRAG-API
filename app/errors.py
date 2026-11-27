"""The API error type, shared domain errors and the JSON error envelope (PLAN.md §4.1)."""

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
    """OpenAI failed after SDK retries, returned unusable output, or has no key configured (§4.1).

    Being an AppError, it is rendered by the shared HTTPException handler as the 503 envelope.
    """

    def __init__(self) -> None:
        super().__init__(
            503,
            "upstream_unavailable",
            "The AI service is unavailable; retry shortly.",
            headers={"Retry-After": "10"},
        )


def source_not_found(source_id: str) -> AppError:
    return AppError(404, "source_not_found", f"Source '{source_id}' was not found.")


def source_busy(source_id: str) -> AppError:
    return AppError(409, "source_busy", f"Source '{source_id}' is busy with another operation; retry later.")


def source_project_mismatch(source_id: str) -> AppError:
    return AppError(
        409,
        "source_project_mismatch",
        f"Source '{source_id}' belongs to another project; a source_id is never reassigned.",
    )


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
