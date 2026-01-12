"""Unit tests for Voice Activity Detection (VAD) state machine."""

import pytest
import numpy as np
import torch

from rtt.core.vad import VoiceActivityDetector, VADStateEnum
from rtt.utils.exceptions import ModelLoadError


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADInitialization:
    """Test suite for VAD initialization."""

    async def test_initialization_defaults(self):
        """Test VAD initialization with default parameters."""
        vad = VoiceActivityDetector()

        assert vad.sample_rate == 16000
        assert vad.silence_threshold_ms == 500
        assert vad.speech_threshold == 0.5
        assert vad.chunk_size_ms == 100
        assert vad.state == VADStateEnum.IN_SILENCE
        assert vad.silence_duration_ms == 0.0
        assert vad.speech_duration_ms == 0.0
        assert vad.model is None

    async def test_initialization_custom_parameters(self):
        """Test VAD initialization with custom parameters."""
        vad = VoiceActivityDetector(
            sample_rate=8000,
            silence_threshold_ms=1000,
            speech_threshold=0.7,
            chunk_size_ms=50,
        )

        assert vad.sample_rate == 8000
        assert vad.silence_threshold_ms == 1000
        assert vad.speech_threshold == 0.7
        assert vad.chunk_size_ms == 50

    async def test_initialization_invalid_sample_rate(self):
        """Test that invalid sample rate raises ValueError."""
        with pytest.raises(ValueError, match="only supports 8000 or 16000 Hz"):
            VoiceActivityDetector(sample_rate=44100)

    async def test_initialization_negative_silence_threshold(self):
        """Test that negative silence threshold raises ValueError."""
        with pytest.raises(ValueError, match="Silence threshold must be non-negative"):
            VoiceActivityDetector(silence_threshold_ms=-100)

    async def test_initialization_invalid_speech_threshold(self):
        """Test that invalid speech threshold raises ValueError."""
        with pytest.raises(ValueError, match="Speech threshold must be in"):
            VoiceActivityDetector(speech_threshold=1.5)

        with pytest.raises(ValueError, match="Speech threshold must be in"):
            VoiceActivityDetector(speech_threshold=-0.1)

    async def test_initialization_invalid_chunk_size(self):
        """Test that invalid chunk size raises ValueError."""
        with pytest.raises(ValueError, match="Chunk size must be positive"):
            VoiceActivityDetector(chunk_size_ms=0)


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADStateMachine:
    """Test suite for VAD state machine transitions."""

    @pytest.fixture
    def mock_vad_model(self, mocker):
        """Create a mock VAD model for testing."""

        class MockVADModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.speech_prob = 0.5

            def forward(self, audio, sample_rate):
                return torch.tensor([self.speech_prob])

            def eval(self):
                pass

        return MockVADModel()

    @pytest.fixture
    async def vad_with_model(self, mock_vad_model, mocker):
        """Create VAD instance with mocked model."""
        vad = VoiceActivityDetector(
            sample_rate=16000,
            silence_threshold_ms=500,
            speech_threshold=0.5,
        )

        # Mock torch.hub.load
        mocker.patch(
            "torch.hub.load",
            return_value=(mock_vad_model, None),
        )

        await vad.load_model()
        return vad, mock_vad_model

    async def test_state_machine_initial_state(self, vad_with_model):
        """Test that VAD starts in IN_SILENCE state."""
        vad, _ = vad_with_model

        assert vad.state == VADStateEnum.IN_SILENCE
        assert vad.silence_duration_ms == 0.0
        assert vad.speech_duration_ms == 0.0

    async def test_transition_silence_to_speech(self, vad_with_model):
        """Test transition from IN_SILENCE to IN_SPEECH."""
        vad, model = vad_with_model

        # Set high speech probability
        model.speech_prob = 0.8

        # Process chunk
        audio = np.random.randn(1600).astype(np.float32)  # 100ms at 16kHz
        state = await vad.process_chunk(audio)

        assert vad.state == VADStateEnum.IN_SPEECH
        assert state.is_speech is True
        assert vad.speech_duration_ms == pytest.approx(100.0, rel=0.1)
        assert vad.silence_duration_ms == 0.0

    async def test_transition_speech_to_trailing_silence(self, vad_with_model):
        """Test transition from IN_SPEECH to IN_TRAILING_SILENCE."""
        vad, model = vad_with_model

        # First, transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)
        assert vad.state == VADStateEnum.IN_SPEECH

        # Now transition to silence
        model.speech_prob = 0.2
        state = await vad.process_chunk(audio)

        assert vad.state == VADStateEnum.IN_TRAILING_SILENCE
        assert state.is_speech is False
        assert vad.silence_duration_ms == pytest.approx(100.0, rel=0.1)

    async def test_transition_trailing_silence_back_to_speech(self, vad_with_model):
        """Test transition from IN_TRAILING_SILENCE back to IN_SPEECH."""
        vad, model = vad_with_model

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        # Transition to trailing silence
        model.speech_prob = 0.2
        await vad.process_chunk(audio)
        assert vad.state == VADStateEnum.IN_TRAILING_SILENCE

        # Resume speech
        model.speech_prob = 0.8
        state = await vad.process_chunk(audio)

        assert vad.state == VADStateEnum.IN_SPEECH
        assert state.is_speech is True
        assert vad.silence_duration_ms == 0.0

    async def test_stay_in_silence(self, vad_with_model):
        """Test staying in IN_SILENCE state."""
        vad, model = vad_with_model

        # Keep speech probability low
        model.speech_prob = 0.2

        audio = np.random.randn(1600).astype(np.float32)

        # Process multiple chunks
        for _ in range(5):
            state = await vad.process_chunk(audio)
            assert vad.state == VADStateEnum.IN_SILENCE
            assert state.is_speech is False

        # Silence duration should accumulate
        assert vad.silence_duration_ms == pytest.approx(500.0, rel=0.1)

    async def test_stay_in_speech(self, vad_with_model):
        """Test staying in IN_SPEECH state."""
        vad, model = vad_with_model

        # First transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        # Keep processing speech
        for _ in range(4):
            state = await vad.process_chunk(audio)
            assert vad.state == VADStateEnum.IN_SPEECH
            assert state.is_speech is True

        # Speech duration should accumulate
        assert vad.speech_duration_ms == pytest.approx(500.0, rel=0.1)
        assert vad.silence_duration_ms == 0.0


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADFinalization:
    """Test suite for VAD finalization logic."""

    @pytest.fixture
    def mock_vad_model(self, mocker):
        """Create a mock VAD model for testing."""

        class MockVADModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.speech_prob = 0.5

            def forward(self, audio, sample_rate):
                return torch.tensor([self.speech_prob])

            def eval(self):
                pass

        return MockVADModel()

    @pytest.fixture
    async def vad_with_model(self, mock_vad_model, mocker):
        """Create VAD instance with mocked model."""
        vad = VoiceActivityDetector(
            sample_rate=16000,
            silence_threshold_ms=500,
            speech_threshold=0.5,
        )

        mocker.patch(
            "torch.hub.load",
            return_value=(mock_vad_model, None),
        )

        await vad.load_model()
        return vad, mock_vad_model

    async def test_should_finalize_after_threshold(self, vad_with_model):
        """Test finalization after silence threshold is reached."""
        vad, model = vad_with_model

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        # Transition to silence
        model.speech_prob = 0.2
        await vad.process_chunk(audio)
        assert vad.state == VADStateEnum.IN_TRAILING_SILENCE

        # Process silence chunks until threshold
        for i in range(4):
            state = await vad.process_chunk(audio)
            if i < 3:
                # Not yet at threshold (500ms)
                assert state.should_finalize is False
            else:
                # At threshold
                assert state.should_finalize is True

    async def test_no_finalize_before_threshold(self, vad_with_model):
        """Test that finalization doesn't happen before threshold."""
        vad, model = vad_with_model

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        # Transition to silence
        model.speech_prob = 0.2
        state = await vad.process_chunk(audio)

        assert state.should_finalize is False
        assert vad.silence_duration_ms < vad.silence_threshold_ms

    async def test_no_finalize_in_silence_state(self, vad_with_model):
        """Test that finalization doesn't happen in IN_SILENCE state."""
        vad, model = vad_with_model

        # Stay in silence
        model.speech_prob = 0.2
        audio = np.random.randn(1600).astype(np.float32)

        # Process many silence chunks
        for _ in range(10):
            state = await vad.process_chunk(audio)
            assert state.should_finalize is False

    async def test_no_finalize_in_speech_state(self, vad_with_model):
        """Test that finalization doesn't happen in IN_SPEECH state."""
        vad, model = vad_with_model

        # Stay in speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)

        # Process many speech chunks
        for _ in range(10):
            state = await vad.process_chunk(audio)
            assert state.should_finalize is False


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADReset:
    """Test suite for VAD reset functionality."""

    @pytest.fixture
    def mock_vad_model(self, mocker):
        """Create a mock VAD model for testing."""

        class MockVADModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.speech_prob = 0.5

            def forward(self, audio, sample_rate):
                return torch.tensor([self.speech_prob])

            def eval(self):
                pass

        return MockVADModel()

    @pytest.fixture
    async def vad_with_model(self, mock_vad_model, mocker):
        """Create VAD instance with mocked model."""
        vad = VoiceActivityDetector(
            sample_rate=16000,
            silence_threshold_ms=500,
            speech_threshold=0.5,
        )

        mocker.patch(
            "torch.hub.load",
            return_value=(mock_vad_model, None),
        )

        await vad.load_model()
        return vad, mock_vad_model

    async def test_reset_from_speech(self, vad_with_model):
        """Test resetting VAD from IN_SPEECH state."""
        vad, model = vad_with_model

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)
        await vad.process_chunk(audio)

        assert vad.state == VADStateEnum.IN_SPEECH
        assert vad.speech_duration_ms > 0

        # Reset
        await vad.reset()

        assert vad.state == VADStateEnum.IN_SILENCE
        assert vad.silence_duration_ms == 0.0
        assert vad.speech_duration_ms == 0.0

    async def test_reset_from_trailing_silence(self, vad_with_model):
        """Test resetting VAD from IN_TRAILING_SILENCE state."""
        vad, model = vad_with_model

        # Transition to speech then trailing silence
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        model.speech_prob = 0.2
        await vad.process_chunk(audio)

        assert vad.state == VADStateEnum.IN_TRAILING_SILENCE

        # Reset
        await vad.reset()

        assert vad.state == VADStateEnum.IN_SILENCE
        assert vad.silence_duration_ms == 0.0
        assert vad.speech_duration_ms == 0.0


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADHelperMethods:
    """Test suite for VAD helper methods."""

    @pytest.fixture
    def mock_vad_model(self, mocker):
        """Create a mock VAD model for testing."""

        class MockVADModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.speech_prob = 0.5

            def forward(self, audio, sample_rate):
                return torch.tensor([self.speech_prob])

            def eval(self):
                pass

        return MockVADModel()

    @pytest.fixture
    async def vad_with_model(self, mock_vad_model, mocker):
        """Create VAD instance with mocked model."""
        vad = VoiceActivityDetector(
            sample_rate=16000,
            silence_threshold_ms=500,
            speech_threshold=0.5,
        )

        mocker.patch(
            "torch.hub.load",
            return_value=(mock_vad_model, None),
        )

        await vad.load_model()
        return vad, mock_vad_model

    async def test_get_current_state(self, vad_with_model):
        """Test get_current_state method."""
        vad, model = vad_with_model

        assert vad.get_current_state() == VADStateEnum.IN_SILENCE

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        assert vad.get_current_state() == VADStateEnum.IN_SPEECH

    async def test_is_in_speech_false(self, vad_with_model):
        """Test is_in_speech returns False in IN_SILENCE state."""
        vad, _ = vad_with_model

        assert vad.is_in_speech() is False

    async def test_is_in_speech_true_during_speech(self, vad_with_model):
        """Test is_in_speech returns True in IN_SPEECH state."""
        vad, model = vad_with_model

        # Transition to speech
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        assert vad.is_in_speech() is True

    async def test_is_in_speech_true_during_trailing_silence(self, vad_with_model):
        """Test is_in_speech returns True in IN_TRAILING_SILENCE state."""
        vad, model = vad_with_model

        # Transition to speech then trailing silence
        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)
        await vad.process_chunk(audio)

        model.speech_prob = 0.2
        await vad.process_chunk(audio)

        assert vad.is_in_speech() is True


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADModelLoading:
    """Test suite for VAD model loading."""

    async def test_model_not_loaded_error(self):
        """Test that processing without loading model raises error."""
        vad = VoiceActivityDetector()

        audio = np.random.randn(1600).astype(np.float32)

        with pytest.raises(RuntimeError, match="VAD model not loaded"):
            await vad.process_chunk(audio)

    async def test_load_model_success(self, mocker):
        """Test successful model loading."""

        class MockVADModel(torch.nn.Module):
            def eval(self):
                pass

        mock_model = MockVADModel()

        mocker.patch(
            "torch.hub.load",
            return_value=(mock_model, None),
        )

        vad = VoiceActivityDetector()
        await vad.load_model()

        assert vad.model is not None

    async def test_load_model_failure(self, mocker):
        """Test model loading failure raises ModelLoadError."""
        mocker.patch(
            "torch.hub.load",
            side_effect=Exception("Network error"),
        )

        vad = VoiceActivityDetector()

        with pytest.raises(ModelLoadError, match="Failed to load Silero VAD model"):
            await vad.load_model()


@pytest.mark.unit
@pytest.mark.asyncio
class TestVADEdgeCases:
    """Test suite for VAD edge cases."""

    @pytest.fixture
    def mock_vad_model(self, mocker):
        """Create a mock VAD model for testing."""

        class MockVADModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.speech_prob = 0.5

            def forward(self, audio, sample_rate):
                return torch.tensor([self.speech_prob])

            def eval(self):
                pass

        return MockVADModel()

    @pytest.fixture
    async def vad_with_model(self, mock_vad_model, mocker):
        """Create VAD instance with mocked model."""
        vad = VoiceActivityDetector(
            sample_rate=16000,
            silence_threshold_ms=500,
            speech_threshold=0.5,
        )

        mocker.patch(
            "torch.hub.load",
            return_value=(mock_vad_model, None),
        )

        await vad.load_model()
        return vad, mock_vad_model

    async def test_threshold_boundary_speech(self, vad_with_model):
        """Test speech detection at exact threshold boundary."""
        vad, model = vad_with_model

        # Exactly at threshold
        model.speech_prob = 0.5
        audio = np.random.randn(1600).astype(np.float32)
        state = await vad.process_chunk(audio)

        # Should be considered speech (>= threshold)
        assert state.is_speech is True

    async def test_threshold_boundary_no_speech(self, vad_with_model):
        """Test silence detection just below threshold."""
        vad, model = vad_with_model

        # Just below threshold
        model.speech_prob = 0.49
        audio = np.random.randn(1600).astype(np.float32)
        state = await vad.process_chunk(audio)

        # Should be considered silence
        assert state.is_speech is False

    async def test_very_short_audio_chunk(self, vad_with_model):
        """Test processing very short audio chunks."""
        vad, model = vad_with_model

        model.speech_prob = 0.8
        # 10ms chunk at 16kHz
        audio = np.random.randn(160).astype(np.float32)
        state = await vad.process_chunk(audio)

        assert state.is_speech is True
        assert vad.speech_duration_ms == pytest.approx(10.0, rel=0.1)

    async def test_concurrent_processing(self, vad_with_model):
        """Test concurrent chunk processing with lock."""
        import asyncio

        vad, model = vad_with_model

        model.speech_prob = 0.8
        audio = np.random.randn(1600).astype(np.float32)

        # Process multiple chunks concurrently
        tasks = [vad.process_chunk(audio) for _ in range(5)]
        await asyncio.gather(*tasks)

        # All should have been processed sequentially due to lock
        # Speech duration should be 5 * 100ms = 500ms
        assert vad.speech_duration_ms == pytest.approx(500.0, rel=0.1)
