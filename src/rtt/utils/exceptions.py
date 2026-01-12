"""Custom exceptions for the RTT application."""


class RTTException(Exception):
    """Base exception for RTT application."""

    pass


class ConfigurationError(RTTException):
    """Raised when configuration is invalid."""

    pass


class ModelLoadError(RTTException):
    """Raised when model loading fails."""

    pass


class AudioProcessingError(RTTException):
    """Raised when audio processing fails."""

    pass


class SessionError(RTTException):
    """Raised when session operation fails."""

    pass


class InferenceError(RTTException):
    """Raised when ASR inference fails."""

    pass
