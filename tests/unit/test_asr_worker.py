"""Unit tests for ASR worker."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rtt.engines.asr_worker import ASRWorker
from rtt.engines.types import InferenceRequest, InferenceResponse
from rtt.utils.exceptions import InferenceError


@pytest.fixture
def mock_model():
    """Create a mock NeMo model for testing."""
    model = MagicMock()
    model.transcribe.return_value = ["hello world"]
    return model


@pytest.fixture
def sample_audio():
    """Create sample audio data."""
    # 1 second of random audio at 16kHz
    return np.random.randn(16000).astype(np.float32)


@pytest.fixture
def inference_request(sample_audio):
    """Create a sample inference request."""
    return InferenceRequest(
        audio=sample_audio,
        sample_rate=16000,
        session_id="test-session-123",
    )


class TestASRWorker:
    """Tests for ASRWorker class."""

    @pytest.mark.asyncio
    async def test_start_stop(self, mock_model):
        """Test starting and stopping the worker."""
        worker = ASRWorker(mock_model, max_workers=2)

        assert worker._executor is None

        await worker.start()
        assert worker._executor is not None

        await worker.stop()
        assert worker._executor is None

    @pytest.mark.asyncio
    async def test_start_already_started(self, mock_model):
        """Test starting an already started worker."""
        worker = ASRWorker(mock_model)

        await worker.start()
        first_executor = worker._executor

        # Starting again should not create new executor
        await worker.start()
        assert worker._executor is first_executor

        await worker.stop()

    @pytest.mark.asyncio
    async def test_stop_not_started(self, mock_model):
        """Test stopping a worker that was never started."""
        worker = ASRWorker(mock_model)

        # Should not raise
        await worker.stop()

    @pytest.mark.asyncio
    async def test_infer_success(self, mock_model, inference_request):
        """Test successful inference."""
        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            response = await worker.infer(inference_request)

            assert isinstance(response, InferenceResponse)
            assert response.text == "hello world"
            assert response.session_id == "test-session-123"
            assert response.duration_ms > 0
            assert response.audio_duration_s == pytest.approx(1.0, abs=0.01)
            assert response.rtf > 0

            # Verify model was called twice (once for text, once for tokens)
            assert mock_model.transcribe.call_count == 2
            # Check first call (for text)
            first_call_args = mock_model.transcribe.call_args_list[0][0][0]
            assert len(first_call_args) == 1  # Batch of 1
            np.testing.assert_array_equal(first_call_args[0], inference_request.audio)

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_infer_empty_audio(self, mock_model):
        """Test inference with empty audio."""
        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            request = InferenceRequest(
                audio=np.array([], dtype=np.float32),
                sample_rate=16000,
                session_id="empty-test",
            )

            response = await worker.infer(request)

            assert response.text == ""
            assert response.tokens == []
            assert response.duration_ms == 0.0
            assert response.audio_duration_s == 0.0

            # Model should not be called for empty audio
            mock_model.transcribe.assert_not_called()

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_infer_not_started(self, mock_model, inference_request):
        """Test inference before starting worker raises error."""
        worker = ASRWorker(mock_model)

        with pytest.raises(RuntimeError, match="Worker not started"):
            await worker.infer(inference_request)

    @pytest.mark.asyncio
    async def test_infer_model_error(self, mock_model, inference_request):
        """Test inference when model raises error."""
        mock_model.transcribe.side_effect = Exception("Model error")

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            with pytest.raises(InferenceError, match="ASR inference failed"):
                await worker.infer(inference_request)

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_infer_multiple_requests(self, mock_model, sample_audio):
        """Test multiple sequential inferences."""
        # Each inference calls transcribe twice: once for text, once for tokens
        # So we need 6 responses total (2 per request)
        mock_model.transcribe.side_effect = [
            ["first"],      # Request 1: text
            Exception("Token extraction"),  # Request 1: tokens (will be caught)
            ["second"],     # Request 2: text
            Exception("Token extraction"),  # Request 2: tokens (will be caught)
            ["third"],      # Request 3: text
            Exception("Token extraction"),  # Request 3: tokens (will be caught)
        ]

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            requests = [
                InferenceRequest(audio=sample_audio, sample_rate=16000, session_id=f"session-{i}")
                for i in range(3)
            ]

            responses = []
            for req in requests:
                resp = await worker.infer(req)
                responses.append(resp)

            assert len(responses) == 3
            assert responses[0].text == "first"
            assert responses[1].text == "second"
            assert responses[2].text == "third"

            # Check statistics
            stats = worker.get_stats()
            assert stats["total_inferences"] == 3
            assert stats["avg_inference_time_ms"] > 0

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_extract_tokens_success(self, mock_model, sample_audio):
        """Test token extraction from model output."""
        # Create mock hypothesis with tokens
        mock_hyp = MagicMock()
        mock_hyp.tokens = [1, 2, 3, 4, 5]

        mock_model.transcribe.side_effect = [
            ["hello world"],  # First call (normal transcribe)
            [mock_hyp],  # Second call (with return_hypotheses)
        ]

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            request = InferenceRequest(
                audio=sample_audio,
                sample_rate=16000,
            )

            response = await worker.infer(request)

            # Should have extracted tokens
            assert response.tokens == [1, 2, 3, 4, 5]

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_extract_tokens_y_sequence(self, mock_model, sample_audio):
        """Test token extraction using y_sequence attribute."""
        # Create mock hypothesis with y_sequence instead of tokens
        mock_hyp = MagicMock()
        del mock_hyp.tokens  # Remove tokens attribute
        mock_hyp.y_sequence = [10, 20, 30]

        mock_model.transcribe.side_effect = [
            ["hello world"],  # First call
            [mock_hyp],  # Second call
        ]

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            request = InferenceRequest(
                audio=sample_audio,
                sample_rate=16000,
            )

            response = await worker.infer(request)

            assert response.tokens == [10, 20, 30]

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_extract_tokens_failure(self, mock_model, sample_audio):
        """Test token extraction fails gracefully."""
        # Make token extraction fail
        mock_model.transcribe.side_effect = [
            ["hello world"],  # First call succeeds
            Exception("Token extraction failed"),  # Second call fails
        ]

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            request = InferenceRequest(
                audio=sample_audio,
                sample_rate=16000,
            )

            response = await worker.infer(request)

            # Should return empty tokens on failure
            assert response.tokens == []
            assert response.text == "hello world"  # Text should still work

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_get_stats_initial(self, mock_model):
        """Test getting statistics before any inference."""
        worker = ASRWorker(mock_model)

        stats = worker.get_stats()

        assert stats["total_inferences"] == 0
        assert stats["total_inference_time_ms"] == 0.0
        assert stats["avg_inference_time_ms"] == 0.0
        assert stats["is_running"] is False

    @pytest.mark.asyncio
    async def test_get_stats_after_inferences(self, mock_model, sample_audio):
        """Test getting statistics after inferences."""
        mock_model.transcribe.return_value = ["test"]

        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            # Run a few inferences
            for i in range(5):
                request = InferenceRequest(
                    audio=sample_audio,
                    sample_rate=16000,
                )
                await worker.infer(request)

            stats = worker.get_stats()

            assert stats["total_inferences"] == 5
            assert stats["total_inference_time_ms"] > 0
            assert stats["avg_inference_time_ms"] > 0
            assert stats["is_running"] is True

            # Average should be total / count
            expected_avg = stats["total_inference_time_ms"] / 5
            assert stats["avg_inference_time_ms"] == pytest.approx(expected_avg, rel=0.1)

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_model, inference_request):
        """Test using worker as async context manager."""
        async with ASRWorker(mock_model) as worker:
            assert worker._executor is not None

            response = await worker.infer(inference_request)
            assert response.text == "hello world"

        # Worker should be stopped after context exit
        assert worker._executor is None

    @pytest.mark.asyncio
    async def test_rtf_calculation(self, mock_model):
        """Test real-time factor calculation."""
        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            # Create audio that takes 2 seconds
            audio = np.random.randn(32000).astype(np.float32)
            request = InferenceRequest(
                audio=audio,
                sample_rate=16000,
            )

            response = await worker.infer(request)

            # RTF should be duration_ms / (audio_duration_s * 1000)
            expected_rtf = response.duration_ms / (response.audio_duration_s * 1000)
            assert response.rtf == pytest.approx(expected_rtf)

            # For 2 seconds of audio
            assert response.audio_duration_s == pytest.approx(2.0, abs=0.01)

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_concurrent_inferences(self, mock_model, sample_audio):
        """Test handling concurrent inference requests."""
        import asyncio

        # Slow transcribe to ensure concurrency
        def slow_transcribe(batch):
            import time

            time.sleep(0.1)
            return ["concurrent test"]

        mock_model.transcribe = slow_transcribe

        worker = ASRWorker(mock_model, max_workers=3)
        await worker.start()

        try:
            # Create multiple requests
            requests = [
                InferenceRequest(
                    audio=sample_audio,
                    sample_rate=16000,
                    session_id=f"concurrent-{i}",
                )
                for i in range(3)
            ]

            # Run them concurrently
            tasks = [worker.infer(req) for req in requests]
            responses = await asyncio.gather(*tasks)

            assert len(responses) == 3
            assert all(r.text == "concurrent test" for r in responses)

            # All should have completed
            stats = worker.get_stats()
            assert stats["total_inferences"] == 3

        finally:
            await worker.stop()

    @pytest.mark.asyncio
    async def test_different_sample_rates(self, mock_model):
        """Test inference with different sample rates."""
        worker = ASRWorker(mock_model)
        await worker.start()

        try:
            # 8kHz audio (0.5 seconds)
            audio_8k = np.random.randn(4000).astype(np.float32)
            request_8k = InferenceRequest(audio=audio_8k, sample_rate=8000)

            response_8k = await worker.infer(request_8k)
            assert response_8k.audio_duration_s == pytest.approx(0.5, abs=0.01)

            # 44.1kHz audio (1 second)
            audio_44k = np.random.randn(44100).astype(np.float32)
            request_44k = InferenceRequest(audio=audio_44k, sample_rate=44100)

            response_44k = await worker.infer(request_44k)
            assert response_44k.audio_duration_s == pytest.approx(1.0, abs=0.01)

        finally:
            await worker.stop()


class TestInferenceRequest:
    """Tests for InferenceRequest dataclass."""

    def test_valid_request(self):
        """Test creating valid inference request."""
        audio = np.zeros(16000, dtype=np.float32)
        request = InferenceRequest(
            audio=audio,
            sample_rate=16000,
            session_id="test",
        )

        assert request.audio.shape == (16000,)
        assert request.sample_rate == 16000
        assert request.session_id == "test"

    def test_invalid_dtype(self):
        """Test request with invalid audio dtype."""
        audio = np.zeros(16000, dtype=np.int16)

        with pytest.raises(ValueError, match="Audio must be float32"):
            InferenceRequest(audio=audio, sample_rate=16000)

    def test_invalid_shape(self):
        """Test request with invalid audio shape."""
        audio = np.zeros((2, 16000), dtype=np.float32)

        with pytest.raises(ValueError, match="Audio must be 1D array"):
            InferenceRequest(audio=audio, sample_rate=16000)

    def test_invalid_sample_rate(self):
        """Test request with invalid sample rate."""
        audio = np.zeros(16000, dtype=np.float32)

        with pytest.raises(ValueError, match="Sample rate must be positive"):
            InferenceRequest(audio=audio, sample_rate=-1)

    def test_optional_session_id(self):
        """Test request without session ID."""
        audio = np.zeros(16000, dtype=np.float32)
        request = InferenceRequest(audio=audio, sample_rate=16000)

        assert request.session_id is None


class TestInferenceResponse:
    """Tests for InferenceResponse dataclass."""

    def test_rtf_calculation(self):
        """Test RTF property calculation."""
        response = InferenceResponse(
            text="test",
            tokens=[1, 2, 3],
            duration_ms=500.0,  # 0.5 seconds inference
            audio_duration_s=1.0,  # 1 second audio
        )

        # RTF = 0.5 / 1.0 = 0.5 (faster than real-time)
        assert response.rtf == pytest.approx(0.5)

    def test_rtf_zero_audio_duration(self):
        """Test RTF with zero audio duration."""
        response = InferenceResponse(
            text="test",
            tokens=[],
            duration_ms=100.0,
            audio_duration_s=0.0,
        )

        assert response.rtf == 0.0

    def test_rtf_slower_than_realtime(self):
        """Test RTF when inference is slower than real-time."""
        response = InferenceResponse(
            text="test",
            tokens=[],
            duration_ms=2000.0,  # 2 seconds inference
            audio_duration_s=1.0,  # 1 second audio
        )

        # RTF = 2.0 / 1.0 = 2.0 (slower than real-time)
        assert response.rtf == pytest.approx(2.0)
