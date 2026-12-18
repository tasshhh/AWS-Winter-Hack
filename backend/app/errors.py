from __future__ import annotations


class AppError(Exception):
    status_code = 400
    code = "error"

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class ProviderUnavailable(AppError):
    status_code = 503
    code = "provider_unavailable"


class QuotaExhausted(ProviderUnavailable):
    code = "quota_exhausted"


class MappingUnverified(ProviderUnavailable):
    code = "provider_mapping_unverified"


class ModelUnavailable(AppError):
    status_code = 503
    code = "model_unavailable"
