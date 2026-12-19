from __future__ import annotations


class AppError(Exception):
    status_code = 400
    code = "error"

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None,
                 details: list | None = None):
        super().__init__(message)
        self.message = message
        self.details = details
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class InvalidRequest(AppError):
    status_code = 422
    code = "invalid_request"


class ProviderUnavailable(AppError):
    status_code = 503
    code = "provider_unavailable"


class RunNotAvailable(ProviderUnavailable):
    """The provider answered, but this run is cancelled or has not started: a fact to tell the passenger, not an outage."""
    code = "run_not_available"
    status_code = 409

    def __init__(self, message: str, *, reason: str):
        super().__init__(message)
        self.reason = reason  # "cancelled" | "not_started"


class ProviderNotFound(ProviderUnavailable):
    """The provider explicitly answered HTTP 404: the train or run was not found at the railway provider."""
    code = "provider_not_found"


class NoRouteAvailable(ProviderUnavailable):
    """The provider returned a valid response for this train/date, but with no usable passenger halt schedule."""
    code = "no_route_available"


class QuotaExhausted(ProviderUnavailable):
    code = "quota_exhausted"


class ProviderRateLimited(ProviderUnavailable):
    """The provider itself answered HTTP 429 (as opposed to our own local quota refusal)."""
    code = "provider_rate_limited"

    def __init__(self, message: str, *, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class MappingUnverified(ProviderUnavailable):
    code = "provider_mapping_unverified"


class ModelUnavailable(AppError):
    status_code = 503
    code = "model_unavailable"
