class DomainError(Exception):
    def __init__(self, message: str, context: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = context or {}


class LLMError(DomainError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMValidationError(LLMError):
    pass


class CacheError(DomainError):
    pass


class CacheUnavailableError(CacheError):
    pass


class DatasetError(DomainError):
    pass


class DatasetNotFoundError(DatasetError):
    pass


class DatasetColumnError(DatasetError):
    pass


class DatasetToolError(DatasetError):
    pass


class RepositoryError(DomainError):
    pass


class SessionNotFoundError(DomainError):
    pass


class OutOfScopeError(DomainError):
    pass


class ValidationError(DomainError):
    pass
