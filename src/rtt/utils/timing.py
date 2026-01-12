"""Timing utilities for latency measurement."""

import time
from contextlib import contextmanager
from typing import Generator

from ..config.logging_config import get_logger

logger = get_logger(__name__)


@contextmanager
def timing_context(operation: str, **extra_context: str | float | int) -> Generator[None, None, None]:
    """Context manager for timing operations.

    Args:
        operation: Name of the operation being timed
        **extra_context: Additional context to log with timing

    Yields:
        None

    Example:
        >>> with timing_context("inference", session_id="abc-123"):
        ...     result = model.infer(audio)
    """
    start_time = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.debug(
            "operation_complete",
            operation=operation,
            duration_ms=round(duration_ms, 2),
            **extra_context,
        )


def get_current_time_ms() -> float:
    """Get current time in milliseconds since epoch.

    Returns:
        Current time in milliseconds
    """
    return time.time() * 1000


class Timer:
    """Simple timer for measuring elapsed time."""

    def __init__(self) -> None:
        """Initialize timer."""
        self._start_time: float | None = None
        self._elapsed: float = 0.0

    def start(self) -> None:
        """Start the timer."""
        self._start_time = time.perf_counter()

    def stop(self) -> float:
        """Stop the timer and return elapsed time.

        Returns:
            Elapsed time in seconds

        Raises:
            RuntimeError: If timer was not started
        """
        if self._start_time is None:
            raise RuntimeError("Timer not started")

        self._elapsed = time.perf_counter() - self._start_time
        self._start_time = None
        return self._elapsed

    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds.

        Returns:
            Elapsed time in milliseconds
        """
        return self._elapsed * 1000

    def reset(self) -> None:
        """Reset the timer."""
        self._start_time = None
        self._elapsed = 0.0
