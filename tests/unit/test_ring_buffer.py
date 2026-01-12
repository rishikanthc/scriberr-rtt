"""Tests for the ring buffer implementation."""

import pytest
import numpy as np

from rtt.core.ring_buffer import RingBuffer


@pytest.mark.unit
@pytest.mark.asyncio
class TestRingBuffer:
    """Test suite for RingBuffer class."""

    async def test_initialization(self):
        """Test ring buffer initialization."""
        buffer = RingBuffer(capacity_samples=1000, sample_rate=16000)

        assert buffer.capacity == 1000
        assert buffer.sample_rate == 16000
        assert buffer.write_index == 0
        assert buffer.total_written == 0
        assert buffer.get_duration_s() == 0.0
        assert buffer.get_available_samples() == 0

    async def test_initialization_invalid_capacity(self):
        """Test that invalid capacity raises ValueError."""
        with pytest.raises(ValueError, match="Capacity must be positive"):
            RingBuffer(capacity_samples=0, sample_rate=16000)

        with pytest.raises(ValueError, match="Capacity must be positive"):
            RingBuffer(capacity_samples=-100, sample_rate=16000)

    async def test_initialization_invalid_sample_rate(self):
        """Test that invalid sample rate raises ValueError."""
        with pytest.raises(ValueError, match="Sample rate must be positive"):
            RingBuffer(capacity_samples=1000, sample_rate=0)

    async def test_append_simple(self):
        """Test appending audio without wrap-around."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        audio = np.ones(50, dtype=np.float32)
        await buffer.append(audio)

        assert buffer.write_index == 50
        assert buffer.total_written == 50
        assert buffer.get_available_samples() == 50

    async def test_append_empty(self):
        """Test appending empty audio array."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        audio = np.array([], dtype=np.float32)
        await buffer.append(audio)

        assert buffer.write_index == 0
        assert buffer.total_written == 0

    async def test_append_multiple_chunks(self):
        """Test appending multiple chunks."""
        buffer = RingBuffer(capacity_samples=200, sample_rate=16000)

        # Append first chunk
        await buffer.append(np.ones(50, dtype=np.float32))
        assert buffer.write_index == 50
        assert buffer.total_written == 50

        # Append second chunk
        await buffer.append(np.ones(30, dtype=np.float32) * 2)
        assert buffer.write_index == 80
        assert buffer.total_written == 80

    async def test_append_with_wrap_around(self):
        """Test appending with circular wrap-around."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Fill buffer partially
        await buffer.append(np.ones(60, dtype=np.float32))
        assert buffer.write_index == 60

        # Append chunk that triggers wrap-around
        await buffer.append(np.ones(60, dtype=np.float32) * 2)

        # Should wrap around: 60 + 60 = 120, 120 % 100 = 20
        assert buffer.write_index == 20
        assert buffer.total_written == 120

    async def test_get_latest_window_no_wrap(self):
        """Test extracting window without wrap-around."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Append data
        data = np.arange(50, dtype=np.float32)
        await buffer.append(data)

        # Extract window
        window = await buffer.get_latest_window(30)

        assert len(window) == 30
        np.testing.assert_array_equal(window, data[20:50])

    async def test_get_latest_window_with_wrap(self):
        """Test extracting window with wrap-around."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Fill buffer past capacity to trigger wrap
        await buffer.append(np.ones(60, dtype=np.float32))
        await buffer.append(np.ones(60, dtype=np.float32) * 2)

        # Extract window that spans wrap-around
        window = await buffer.get_latest_window(50)

        assert len(window) == 50
        # Last 50 samples should be all 2s (from second append)
        np.testing.assert_array_almost_equal(window, np.ones(50) * 2)

    async def test_get_latest_window_more_than_available(self):
        """Test requesting more samples than available."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        await buffer.append(np.ones(30, dtype=np.float32))

        # Request more than available
        window = await buffer.get_latest_window(50)

        # Should only return 30 samples
        assert len(window) == 30
        np.testing.assert_array_equal(window, np.ones(30))

    async def test_get_latest_window_empty_buffer(self):
        """Test extracting window from empty buffer."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        window = await buffer.get_latest_window(50)

        assert len(window) == 0

    async def test_get_all_available(self):
        """Test getting all available audio."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        await buffer.append(np.ones(60, dtype=np.float32))

        all_audio = await buffer.get_all_available()

        assert len(all_audio) == 60
        np.testing.assert_array_equal(all_audio, np.ones(60))

    async def test_get_all_available_after_wrap(self):
        """Test getting all audio after wrap-around."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Exceed capacity
        await buffer.append(np.ones(60, dtype=np.float32))
        await buffer.append(np.ones(60, dtype=np.float32) * 2)

        all_audio = await buffer.get_all_available()

        # Should return 100 samples (capacity)
        assert len(all_audio) == 100

    async def test_get_duration_s(self):
        """Test duration calculation."""
        sample_rate = 16000
        # Use larger capacity to test duration properly
        buffer = RingBuffer(capacity_samples=32000, sample_rate=sample_rate)

        # Empty buffer
        assert buffer.get_duration_s() == 0.0

        # Append 1 second of audio
        await buffer.append(np.ones(sample_rate, dtype=np.float32))
        assert buffer.get_duration_s() == pytest.approx(1.0)

        # Append 0.5 seconds more
        await buffer.append(np.ones(sample_rate // 2, dtype=np.float32))
        assert buffer.get_duration_s() == pytest.approx(1.5)

    async def test_clear(self):
        """Test clearing the buffer."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        await buffer.append(np.ones(50, dtype=np.float32))

        assert buffer.total_written == 50

        await buffer.clear()

        assert buffer.write_index == 0
        assert buffer.total_written == 0
        assert buffer.get_duration_s() == 0.0

    async def test_overwrite_old_data(self):
        """Test that old data is correctly overwritten."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Fill with ones
        await buffer.append(np.ones(100, dtype=np.float32))

        # Overwrite with twos
        await buffer.append(np.ones(50, dtype=np.float32) * 2)

        # Get all data
        all_data = await buffer.get_all_available()

        # First 50 should still be ones (not overwritten yet)
        # Last 50 should be twos
        expected = np.concatenate([np.ones(50), np.ones(50) * 2])
        np.testing.assert_array_almost_equal(all_data, expected)

    async def test_concurrent_operations(self):
        """Test concurrent append and read operations."""
        import asyncio

        buffer = RingBuffer(capacity_samples=1000, sample_rate=16000)

        async def append_task():
            for i in range(10):
                await buffer.append(np.ones(50, dtype=np.float32) * i)
                await asyncio.sleep(0.001)  # Small delay

        async def read_task():
            for _ in range(10):
                window = await buffer.get_latest_window(100)
                assert len(window) <= 100
                await asyncio.sleep(0.001)  # Small delay

        # Run concurrently
        await asyncio.gather(append_task(), read_task())

        # Should have appended 10 * 50 = 500 samples
        assert buffer.total_written == 500

    async def test_large_chunk_append(self):
        """Test appending chunk larger than capacity."""
        buffer = RingBuffer(capacity_samples=100, sample_rate=16000)

        # Append chunk larger than capacity
        large_chunk = np.arange(150, dtype=np.float32)
        await buffer.append(large_chunk)

        # Should have wrapped around multiple times
        assert buffer.total_written == 150

        # Get all available (should be last 100 samples)
        all_data = await buffer.get_all_available()
        assert len(all_data) == 100

        # Should contain samples 50-149 (last 100 samples)
        np.testing.assert_array_equal(all_data, large_chunk[50:])
