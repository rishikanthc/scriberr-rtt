"""Unit tests for SessionManager orchestration."""

import asyncio
from unittest.mock import AsyncMock, Mock, call

import numpy as np
import pytest

from rtt.config.settings import Settings
from rtt.core.events import TranscriptDelta, TranscriptEvent, VADResult
from rtt.core.session import SessionState, StabilizerState
from rtt.core.session_manager import SessionManager
from rtt.utils.exceptions import SessionError


class MockVADEngine:
    """Mock VAD engine for testing."""

    def __init__(self):
        self.process_chunk = AsyncMock(
            return_value=VADResult(
                is_speech=True,
                silence_duration_ms=0.0,
                speech_duration_ms=100.0,
                should_finalize=False,
            )
        )


class MockASREngine:
    """Mock ASR engine for testing."""

    def __init__(self):
        self.infer = AsyncMock(return_value=["hello", "world"])


class MockTokenStabilizer:
    """Mock token stabilizer for testing."""

    def __init__(self):
        self.process_partial_calls = []
        self.finalize_calls = []
        self.reset_calls = []
        self.committed_tokens = []
        self.unstable_tokens = []

    async def process_partial(self, tokens):
        """Mock process_partial method."""
        self.process_partial_calls.append(tokens)
        # Return a delta with the tokens split
        return TranscriptDelta(
            committed_tokens=self.committed_tokens.copy(),
            unstable_tokens=tokens if not self.committed_tokens else tokens[len(self.committed_tokens):],
            is_final=False,
        )

    async def finalize(self, tokens):
        """Mock finalize method."""
        self.finalize_calls.append(tokens)
        return TranscriptDelta(
            committed_tokens=tokens,
            unstable_tokens=[],
            is_final=True,
        )

    async def reset(self):
        """Mock reset method."""
        self.reset_calls.append(True)
        self.committed_tokens = []
        self.unstable_tokens = []


@pytest.fixture
def test_settings():
    """Create test settings."""
    return Settings(
        host="127.0.0.1",
        port=8000,
        log_level="DEBUG",
        model_name="nvidia/parakeet-tdt-0.6b",
        device="cpu",
        sample_rate=16000,
        max_buffer_s=5.0,
        window_s=1.0,
        tick_interval_ms=100,
        stability_k=3,
        vad_silence_ms=500,
        max_concurrent_sessions=2,
    )


@pytest.fixture
def mock_vad():
    """Create mock VAD engine."""
    return MockVADEngine()


@pytest.fixture
def mock_asr():
    """Create mock ASR engine."""
    return MockASREngine()


@pytest.fixture
def mock_stabilizer():
    """Create mock stabilizer."""
    return MockTokenStabilizer()


@pytest.fixture
def session_manager(test_settings, mock_vad, mock_asr, mock_stabilizer):
    """Create session manager for testing."""
    return SessionManager(
        settings=test_settings,
        vad_engine=mock_vad,
        asr_engine=mock_asr,
        stabilizer=mock_stabilizer,
    )


class TestSessionManagerInitialization:
    """Tests for SessionManager initialization."""

    def test_initialization(self, session_manager, test_settings):
        """Test session manager initialization."""
        assert session_manager.settings == test_settings
        assert session_manager.vad_engine is not None
        assert session_manager.asr_engine is not None
        assert session_manager.stabilizer is not None
        assert session_manager.sessions == {}
        assert session_manager.event_callbacks == []

    def test_register_callback(self, session_manager):
        """Test registering event callbacks."""
        callback = Mock()
        session_manager.register_callback(callback)

        assert callback in session_manager.event_callbacks
        assert len(session_manager.event_callbacks) == 1

    def test_register_multiple_callbacks(self, session_manager):
        """Test registering multiple callbacks."""
        callback1 = Mock()
        callback2 = Mock()

        session_manager.register_callback(callback1)
        session_manager.register_callback(callback2)

        assert callback1 in session_manager.event_callbacks
        assert callback2 in session_manager.event_callbacks
        assert len(session_manager.event_callbacks) == 2

    def test_unregister_callback(self, session_manager):
        """Test unregistering callback."""
        callback = Mock()
        session_manager.register_callback(callback)
        session_manager.unregister_callback(callback)

        assert callback not in session_manager.event_callbacks
        assert len(session_manager.event_callbacks) == 0

    def test_unregister_nonexistent_callback(self, session_manager):
        """Test unregistering callback that doesn't exist."""
        callback = Mock()
        # Should not raise error
        session_manager.unregister_callback(callback)


class TestSessionCreation:
    """Tests for session creation and lifecycle."""

    @pytest.mark.asyncio
    async def test_create_session(self, session_manager):
        """Test creating a session."""
        session_id = await session_manager.create_session()

        assert session_id is not None
        assert session_id in session_manager.sessions
        assert session_manager.get_active_session_count() == 1

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_create_session_with_custom_id(self, session_manager):
        """Test creating a session with custom ID."""
        custom_id = "custom-session-123"
        session_id = await session_manager.create_session(session_id=custom_id)

        assert session_id == custom_id
        assert session_id in session_manager.sessions

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_create_session_max_concurrent_exceeded(self, session_manager):
        """Test creating session when max concurrent limit exceeded."""
        # Create max allowed sessions
        session1 = await session_manager.create_session()
        session2 = await session_manager.create_session()

        # Attempt to create one more (should fail)
        with pytest.raises(SessionError, match="Maximum concurrent sessions"):
            await session_manager.create_session()

        # Clean up
        await session_manager.cleanup_session(session1)
        await session_manager.cleanup_session(session2)

    @pytest.mark.asyncio
    async def test_create_duplicate_session_id(self, session_manager):
        """Test creating session with duplicate ID."""
        session_id = await session_manager.create_session(session_id="test-session")

        with pytest.raises(SessionError, match="already exists"):
            await session_manager.create_session(session_id="test-session")

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_get_session(self, session_manager):
        """Test getting a session."""
        session_id = await session_manager.create_session()

        session = session_manager.get_session(session_id)
        assert session is not None
        assert session.session_id == session_id

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_get_nonexistent_session(self, session_manager):
        """Test getting a nonexistent session."""
        session = session_manager.get_session("nonexistent")
        assert session is None


class TestAudioProcessing:
    """Tests for audio chunk processing."""

    @pytest.mark.asyncio
    async def test_on_audio_chunk(self, session_manager, mock_vad):
        """Test processing audio chunk."""
        session_id = await session_manager.create_session()
        audio = np.random.randn(1600).astype(np.float32)

        # Set VAD to return speech state
        mock_vad.process_chunk.return_value = VADResult(
            is_speech=True,
            silence_duration_ms=0.0,
            speech_duration_ms=100.0,
            should_finalize=False,
        )

        await session_manager.on_audio_chunk(session_id, audio)

        session = session_manager.get_session(session_id)
        assert session.metrics.audio_chunks_received == 1
        assert session.metrics.total_audio_samples == 1600
        assert session.vad_context.is_speech is True

        # Verify VAD was called
        mock_vad.process_chunk.assert_called_once_with(audio)

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_on_audio_chunk_multiple(self, session_manager, mock_vad):
        """Test processing multiple audio chunks."""
        session_id = await session_manager.create_session()
        audio1 = np.random.randn(1600).astype(np.float32)
        audio2 = np.random.randn(1600).astype(np.float32)

        mock_vad.process_chunk.return_value = VADResult(
            is_speech=True,
            silence_duration_ms=0.0,
            speech_duration_ms=200.0,
            should_finalize=False,
        )

        await session_manager.on_audio_chunk(session_id, audio1)
        await session_manager.on_audio_chunk(session_id, audio2)

        session = session_manager.get_session(session_id)
        assert session.metrics.audio_chunks_received == 2
        assert session.metrics.total_audio_samples == 3200

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_on_audio_chunk_nonexistent_session(self, session_manager):
        """Test processing audio for nonexistent session."""
        audio = np.random.randn(1600).astype(np.float32)

        with pytest.raises(SessionError, match="not found"):
            await session_manager.on_audio_chunk("nonexistent", audio)

    @pytest.mark.asyncio
    async def test_on_audio_chunk_closed_session(self, session_manager):
        """Test processing audio for closed session."""
        session_id = await session_manager.create_session()
        audio = np.random.randn(1600).astype(np.float32)

        # Close session
        session = session_manager.get_session(session_id)
        session.mark_closed()

        with pytest.raises(SessionError, match="is closed"):
            await session_manager.on_audio_chunk(session_id, audio)

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_vad_state_update_to_speech(self, session_manager, mock_vad):
        """Test VAD state update to speech."""
        session_id = await session_manager.create_session()
        audio = np.random.randn(1600).astype(np.float32)

        # Set VAD to return speech
        mock_vad.process_chunk.return_value = VADResult(
            is_speech=True,
            silence_duration_ms=0.0,
            speech_duration_ms=100.0,
            should_finalize=False,
        )

        await session_manager.on_audio_chunk(session_id, audio)

        session = session_manager.get_session(session_id)
        assert session.vad_context.is_speech is True
        assert session.vad_context.speech_duration_ms == 100.0
        assert session.vad_context.silence_duration_ms == 0.0

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_vad_state_update_to_silence(self, session_manager, mock_vad):
        """Test VAD state update to silence."""
        session_id = await session_manager.create_session()
        audio = np.random.randn(1600).astype(np.float32)

        # Set VAD to return silence
        mock_vad.process_chunk.return_value = VADResult(
            is_speech=False,
            silence_duration_ms=300.0,
            speech_duration_ms=0.0,
            should_finalize=False,
        )

        await session_manager.on_audio_chunk(session_id, audio)

        session = session_manager.get_session(session_id)
        assert session.vad_context.is_speech is False
        assert session.vad_context.silence_duration_ms == 300.0

        # Clean up
        await session_manager.cleanup_session(session_id)


class TestTickExecution:
    """Tests for tick execution and orchestration."""

    @pytest.mark.asyncio
    async def test_tick_with_insufficient_audio(self, session_manager):
        """Test tick skips when insufficient audio in buffer."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Set VAD to speech so tick doesn't skip for silence
        session.vad_context.is_speech = True

        # Execute tick (buffer is empty, should skip)
        await session_manager._tick(session_id)

        # Should not increment inference count
        assert session.metrics.inference_count == 0

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_tick_with_silence_state(self, session_manager):
        """Test tick skips when in silence state."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Add audio to buffer
        audio = np.random.randn(16000).astype(np.float32)
        await session.ring_buffer.append(audio)

        # Set VAD to silence
        session.vad_context.is_speech = False

        # Execute tick
        await session_manager._tick(session_id)

        # Should not increment inference count
        assert session.metrics.inference_count == 0

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_tick_with_valid_audio(
        self, session_manager, mock_asr, mock_stabilizer
    ):
        """Test tick executes inference with valid audio."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Add sufficient audio to buffer
        audio = np.random.randn(16000).astype(np.float32)
        await session.ring_buffer.append(audio)

        # Set VAD to speech
        session.vad_context.is_speech = True

        # Set ASR to return tokens
        mock_asr.infer.return_value = ["hello", "world"]

        # Execute tick
        await session_manager._tick(session_id)

        # Should increment inference count
        assert session.metrics.inference_count == 1
        assert session.metrics.inference_success_count == 1

        # Verify ASR was called
        assert mock_asr.infer.called

        # Verify stabilizer was called
        assert len(mock_stabilizer.process_partial_calls) == 1

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_tick_inference_error(self, session_manager, mock_asr):
        """Test tick handles inference errors."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Add sufficient audio to buffer
        audio = np.random.randn(16000).astype(np.float32)
        await session.ring_buffer.append(audio)

        # Set VAD to speech
        session.vad_context.is_speech = True

        # Make ASR raise an error
        mock_asr.infer.side_effect = RuntimeError("Inference failed")

        # Execute tick (should not raise)
        await session_manager._tick(session_id)

        # Should increment error count
        assert session.metrics.inference_count == 1
        assert session.metrics.inference_error_count == 1
        assert session.metrics.inference_success_count == 0

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_tick_emits_event_on_new_commits(
        self, session_manager, mock_asr, mock_stabilizer
    ):
        """Test tick emits event when new tokens committed."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Register callback
        callback = Mock()
        session_manager.register_callback(callback)

        # Add sufficient audio to buffer
        audio = np.random.randn(16000).astype(np.float32)
        await session.ring_buffer.append(audio)

        # Set VAD to speech
        session.vad_context.is_speech = True

        # Make stabilizer return tokens with committed
        mock_stabilizer.committed_tokens = ["hello"]

        # Execute tick
        await session_manager._tick(session_id)

        # Verify callback was called
        assert callback.called
        event = callback.call_args[0][0]
        assert isinstance(event, TranscriptEvent)
        assert event.session_id == session_id
        assert not event.delta.is_final

        # Clean up
        await session_manager.cleanup_session(session_id)


class TestFinalization:
    """Tests for session finalization."""

    @pytest.mark.asyncio
    async def test_finalize_session(self, session_manager):
        """Test session finalization."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Set up state for finalization
        session.stabilizer_state.committed_tokens = ["hello"]
        session.stabilizer_state.unstable_tokens = ["world"]
        session.vad_context.is_speech = False
        session.vad_context.silence_duration_ms = 600.0

        # Register callback
        callback = Mock()
        session_manager.register_callback(callback)

        # Finalize
        await session_manager._finalize_session(session)

        # Verify unstable tokens were committed to cumulative transcript
        assert "world" in session.cumulative_transcript
        assert "hello" in session.cumulative_transcript

        # Verify stabilizer state was reset for next utterance
        assert session.stabilizer_state.committed_tokens == []
        assert session.stabilizer_state.unstable_tokens == []

        # Verify state was reset
        assert session.session_state == SessionState.ACTIVE
        assert session.vad_context.is_speech is False
        assert session.ring_buffer.get_available_samples() == 0

        # Verify callback was called with final event
        assert callback.called
        event = callback.call_args[0][0]
        assert event.delta.is_final

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_should_finalize_in_tick(self, session_manager):
        """Test tick detects finalization threshold."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Set up state for finalization
        session.vad_context.is_speech = False
        session.vad_context.silence_duration_ms = 600.0
        session.vad_context.should_finalize = True
        session.metrics.tick_count = 6

        # Register callback to capture finalization
        callback = Mock()
        session_manager.register_callback(callback)

        # Execute tick
        await session_manager._tick(session_id)

        # Verify finalization occurred
        assert callback.called
        event = callback.call_args[0][0]
        assert event.delta.is_final

        # Clean up
        await session_manager.cleanup_session(session_id)


class TestEventEmission:
    """Tests for event emission."""

    def test_transcript_event_creation(self):
        """Test TranscriptEvent creation."""
        delta = TranscriptDelta(
            committed_tokens=["hello"],
            unstable_tokens=["world"],
            is_final=False,
        )
        event = TranscriptEvent(
            delta=delta,
            timestamp_ms=1000,
            session_id="test",
        )

        assert event.session_id == "test"
        assert not event.delta.is_final
        assert event.delta.committed_tokens == ["hello"]
        assert event.delta.unstable_tokens == ["world"]
        assert event.timestamp_ms == 1000

    def test_transcript_delta_text_methods(self):
        """Test TranscriptDelta text methods."""
        delta = TranscriptDelta(
            committed_tokens=["hello", "world"],
            unstable_tokens=["how", "are"],
            is_final=False,
        )

        assert delta.get_committed_text() == "hello world"
        assert delta.get_full_text() == "hello world how are"

    @pytest.mark.asyncio
    async def test_emit_event(self, session_manager):
        """Test event emission to callbacks."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Set up session state
        session.stabilizer_state.committed_tokens = ["hello"]
        session.stabilizer_state.unstable_tokens = ["world"]

        # Register multiple callbacks
        callback1 = Mock()
        callback2 = Mock()
        session_manager.register_callback(callback1)
        session_manager.register_callback(callback2)

        # Create delta and emit event
        delta = TranscriptDelta(
            committed_tokens=["hello"],
            unstable_tokens=["world"],
            is_final=False,
        )
        await session_manager._emit_event(session, delta)

        # Verify both callbacks were called
        assert callback1.called
        assert callback2.called

        # Verify event details
        event1 = callback1.call_args[0][0]
        assert event1.delta.committed_tokens == ["hello"]
        assert event1.delta.unstable_tokens == ["world"]

        # Clean up
        await session_manager.cleanup_session(session_id)

    @pytest.mark.asyncio
    async def test_emit_event_callback_error(self, session_manager):
        """Test event emission handles callback errors gracefully."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Register callback that raises error
        def error_callback(event):
            raise RuntimeError("Callback error")

        session_manager.register_callback(error_callback)

        # Create delta
        delta = TranscriptDelta(
            committed_tokens=[],
            unstable_tokens=[],
            is_final=False,
        )

        # Should not raise (errors are logged)
        await session_manager._emit_event(session, delta)

        # Clean up
        await session_manager.cleanup_session(session_id)


class TestSessionCleanup:
    """Tests for session cleanup."""

    @pytest.mark.asyncio
    async def test_cleanup_session(self, session_manager):
        """Test cleaning up a session."""
        session_id = await session_manager.create_session()
        assert session_id in session_manager.sessions

        # Add some audio
        audio = np.random.randn(1600).astype(np.float32)
        await session_manager.on_audio_chunk(session_id, audio)

        # Clean up
        await session_manager.cleanup_session(session_id)

        # Verify session is removed
        assert session_id not in session_manager.sessions
        assert session_manager.get_active_session_count() == 0

    @pytest.mark.asyncio
    async def test_cleanup_nonexistent_session(self, session_manager):
        """Test cleaning up nonexistent session raises error."""
        with pytest.raises(SessionError, match="not found"):
            await session_manager.cleanup_session("nonexistent")

    @pytest.mark.asyncio
    async def test_cleanup_all_sessions(self, session_manager):
        """Test cleaning up all sessions."""
        session1 = await session_manager.create_session()
        session2 = await session_manager.create_session()

        assert session_manager.get_active_session_count() == 2

        await session_manager.cleanup_all_sessions()

        assert session_manager.get_active_session_count() == 0
        assert len(session_manager.sessions) == 0

    @pytest.mark.asyncio
    async def test_tick_task_cancelled_on_cleanup(self, session_manager):
        """Test tick task is cancelled during cleanup."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Verify tick task is running
        assert session.tick_task is not None
        assert not session.tick_task.done()

        # Clean up
        await session_manager.cleanup_session(session_id)

        # Tick task should be cancelled
        assert session.tick_task.done()


class TestBackpressure:
    """Tests for backpressure handling."""

    @pytest.mark.asyncio
    async def test_tick_skipped_when_locked(self, session_manager, mock_asr):
        """Test tick is skipped when previous tick is still running."""
        session_id = await session_manager.create_session()
        session = session_manager.get_session(session_id)

        # Add audio
        audio = np.random.randn(16000).astype(np.float32)
        await session.ring_buffer.append(audio)
        session.vad_context.is_speech = True

        # Make ASR slow
        async def slow_infer(audio):
            await asyncio.sleep(1.0)
            return ["hello"]

        mock_asr.infer = slow_infer

        # Acquire lock manually
        await session.tick_lock.acquire()

        try:
            # Execute tick (should be skipped)
            await session_manager._tick(session_id)

            # Inference should not have been called
            assert session.metrics.inference_count == 0
        finally:
            session.tick_lock.release()

        # Clean up
        await session_manager.cleanup_session(session_id)
