"""Ring buffer for efficient streaming audio storage."""

import asyncio
from typing import Optional

import numpy as np

from ..config.logging_config import get_logger

logger = get_logger(__name__)


class RingBuffer:
    """Circular buffer for streaming audio with efficient sliding window extraction.

    The ring buffer maintains a fixed-size circular buffer of audio samples,
    automatically overwriting the oldest data when capacity is exceeded.
    """

    def __init__(self, capacity_samples: int, sample_rate: int) -> None:
        """Initialize the ring buffer.

        Args:
            capacity_samples: Maximum number of samples to store
            sample_rate: Audio sample rate in Hz
        """
        if capacity_samples <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity_samples}")
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")

        self.capacity = capacity_samples
        self.sample_rate = sample_rate

        # Pre-allocate buffer
        self.buffer = np.zeros(capacity_samples, dtype=np.float32)

        # Write position and total samples written
        self.write_index = 0
        self.total_written = 0

        # Lock for thread safety
        self._lock = asyncio.Lock()

        logger.debug(
            "ring_buffer_initialized",
            capacity_samples=capacity_samples,
            capacity_s=capacity_samples / sample_rate,
            sample_rate=sample_rate,
        )

    async def append(self, audio: np.ndarray) -> None:
        """Append audio chunk to the buffer.

        Overwrites oldest data if capacity is exceeded.

        Args:
            audio: Audio samples to append (float32)
        """
        async with self._lock:
            chunk_len = len(audio)

            if chunk_len == 0:
                return

            # Handle wrap-around
            space_to_end = self.capacity - self.write_index

            if chunk_len <= space_to_end:
                # Simple case: no wrap-around needed
                self.buffer[self.write_index : self.write_index + chunk_len] = audio
            else:
                # Split write for wrap-around
                self.buffer[self.write_index :] = audio[:space_to_end]
                remaining = chunk_len - space_to_end
                self.buffer[:remaining] = audio[space_to_end:]

            # Update indices
            self.write_index = (self.write_index + chunk_len) % self.capacity
            self.total_written += chunk_len

            logger.debug(
                "audio_appended",
                chunk_samples=chunk_len,
                chunk_ms=round(chunk_len / self.sample_rate * 1000, 2),
                total_written=self.total_written,
                buffer_fill_ratio=round(
                    min(self.total_written, self.capacity) / self.capacity, 2
                ),
            )

    async def get_latest_window(self, window_samples: int) -> np.ndarray:
        """Extract the most recent window of samples.

        Args:
            window_samples: Number of samples to extract

        Returns:
            Contiguous array of the most recent samples (may be shorter if not enough data)
        """
        async with self._lock:
            # Determine how many samples are available
            available = min(window_samples, self.total_written, self.capacity)

            if available == 0:
                return np.array([], dtype=np.float32)

            # Calculate read start position
            read_end = self.write_index
            read_start = (read_end - available) % self.capacity

            # Extract window (handle wrap-around)
            if read_start < read_end:
                # No wrap-around: simple slice and copy
                return self.buffer[read_start:read_end].copy()
            else:
                # Wrapped case: concatenate two segments
                return np.concatenate(
                    [
                        self.buffer[read_start:],  # From read_start to end
                        self.buffer[:read_end],  # From start to write_index
                    ]
                )

    async def get_all_available(self) -> np.ndarray:
        """Get all audio currently in buffer.

        Returns:
            All available audio samples
        """
        return await self.get_latest_window(self.capacity)

    def get_duration_s(self) -> float:
        """Get duration of audio currently in buffer.

        Returns:
            Duration in seconds
        """
        available = min(self.total_written, self.capacity)
        return available / self.sample_rate

    def get_available_samples(self) -> int:
        """Get number of samples currently in buffer.

        Returns:
            Number of available samples
        """
        return min(self.total_written, self.capacity)

    async def clear(self) -> None:
        """Clear the buffer and reset state."""
        async with self._lock:
            self.buffer.fill(0.0)
            self.write_index = 0
            self.total_written = 0

            logger.debug("ring_buffer_cleared")
