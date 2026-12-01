"""The worker's error types.

`status_code` classifies a failure: 4xx means the job can never succeed (the document is marked
skipped and BullMQ does not retry it); anything else is transient (marked failed, retried).
`code` is stable and machine-readable; `detail` is a message safe to store in Redis.
"""


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.detail = message


class UpstreamUnavailableError(AppError):
    """OpenAI failed after SDK retries, returned unusable output, or has no key configured."""

    def __init__(self) -> None:
        super().__init__(500, "upstream_unavailable", "The AI service is unavailable; retry shortly.")


class RateLimitExceededError(AppError):
    """OpenAI still answered 429 after the SDK's own retries. Transient: the job is retried later
    with BullMQ's backoff and the document is never marked failed."""

    def __init__(self) -> None:
        super().__init__(503, "rate_limited", "The AI service is rate limiting requests; the job will be retried.")
