"""Unit tests for Session state management."""

import pytest

from rtt.core.ring_buffer import RingBuffer
from rtt.core.session import (
    Session,
    SessionMetrics,
    SessionState,
    StabilizerState,
    VADContext,
)


class TestVADContext:
    """Tests for VADContext."""

    def test_vad_context_initial_state(self):
        """Test VAD context initial state."""
        vad = VADContext()

        assert vad.is_speech is False
        assert vad.silence_duration_ms == 0.0
        assert vad.speech_duration_ms == 0.0
        assert vad.should_finalize is False

    def test_vad_context_state_transitions(self):
        """Test VAD context state tracking."""
        vad = VADContext()

        # Transition to speech
        vad.is_speech = True
        vad.speech_duration_ms = 100.0

        assert vad.is_speech is True
        assert vad.speech_duration_ms == 100.0

        # Transition to silence
        vad.is_speech = False
        vad.silence_duration_ms = 200.0

        assert vad.is_speech is False
        assert vad.silence_duration_ms == 200.0


class TestStabilizerState:
    """Tests for StabilizerState."""

    def test_stabilizer_state_initial(self):
        """Test stabilizer state initialization."""
        state = StabilizerState()

        assert state.committed_tokens == []
        assert state.unstable_tokens == []

    def test_stabilizer_state_updates(self):
        """Test stabilizer state updates."""
        state = StabilizerState()

        # Add committed and unstable tokens
        state.committed_tokens = ["hello", "world"]
        state.unstable_tokens = ["how", "are"]

        assert state.committed_tokens == ["hello", "world"]
        assert state.unstable_tokens == ["how", "are"]


class TestSessionMetrics:
    """Tests for SessionMetrics."""

    def test_metrics_initial_state(self):
        """Test metrics initialization."""
        metrics = SessionMetrics()

        assert metrics.audio_chunks_received == 0
        assert metrics.total_audio_samples == 0
        assert metrics.inference_count == 0
        assert metrics.inference_success_count == 0
        assert metrics.inference_error_count == 0
        assert metrics.events_emitted == 0
        assert metrics.tick_count == 0
        assert metrics.created_at is not None

    def test_metrics_updates(self):
        """Test metrics updates."""
        metrics = SessionMetrics()

        metrics.audio_chunks_received = 10
        metrics.total_audio_samples = 16000
        metrics.inference_count = 5
        metrics.inference_success_count = 4
        metrics.inference_error_count = 1
        metrics.events_emitted = 3
        metrics.tick_count = 50

        assert metrics.audio_chunks_received == 10
        assert metrics.total_audio_samples == 16000
        assert metrics.inference_count == 5
        assert metrics.inference_success_count == 4
        assert metrics.inference_error_count == 1
        assert metrics.events_emitted == 3
        assert metrics.tick_count == 50


class TestSession:
    """Tests for Session state."""

    @pytest.fixture
    def ring_buffer(self):
        """Create a ring buffer for testing."""
        return RingBuffer(capacity_samples=16000, sample_rate=16000)

    @pytest.fixture
    def session(self, ring_buffer):
        """Create a session for testing."""
        return Session(
            session_id="test-session",
            ring_buffer=ring_buffer,
            sample_rate=16000,
            window_samples=32000,
            stability_k=3,
            vad_silence_threshold_ms=500,
        )

    def test_session_initialization(self, session):
        """Test session initialization."""
        assert session.session_id == "test-session"
        assert session.session_state == SessionState.ACTIVE
        assert session.sample_rate == 16000
        assert session.window_samples == 32000
        assert session.stability_k == 3
        assert session.vad_silence_threshold_ms == 500
        assert session.vad_context.state == VADState.UNKNOWN
        assert session.stabilizer_state.committed_tokens == []
        assert session.tick_task is None

    def test_get_duration_s(self, session):
        """Test get_duration_s calculation."""
        session.metrics.total_audio_samples = 16000
        assert session.get_duration_s() == 1.0

        session.metrics.total_audio_samples = 32000
        assert session.get_duration_s() == 2.0

    def test_get_committed_text_empty(self, session):
        """Test get_committed_text with no tokens."""
        assert session.get_committed_text() == ""

    def test_get_committed_text(self, session):
        """Test get_committed_text with tokens."""
        session.stabilizer_state.committed_tokens = ["hello", "world"]
        assert session.get_committed_text() == "hello world"

    def test_get_partial_text_empty(self, session):
        """Test get_partial_text with no tokens."""
        assert session.get_partial_text() == ""

    def test_get_partial_text_committed_only(self, session):
        """Test get_partial_text with only committed tokens."""
        session.stabilizer_state.committed_tokens = ["hello", "world"]
        assert session.get_partial_text() == "hello world"

    def test_get_partial_text_with_unstable(self, session):
        """Test get_partial_text with committed and unstable tokens."""
        session.stabilizer_state.committed_tokens = ["hello", "world"]
        session.stabilizer_state.unstable_tokens = ["how", "are", "you"]
        assert session.get_partial_text() == "hello world how are you"

    def test_is_in_speech(self, session):
        """Test is_in_speech detection."""
        session.vad_context.is_speech = False
        assert not session.is_in_speech()

        session.vad_context.is_speech = True
        assert session.is_in_speech()

    def test_is_in_silence(self, session):
        """Test is_in_silence detection."""
        session.vad_context.is_speech = True
        assert not session.is_in_silence()

        session.vad_context.is_speech = False
        assert session.is_in_silence()

    def test_should_finalize_not_active(self, session):
        """Test should_finalize returns False if not active."""
        session.session_state = SessionState.FINALIZED
        session.vad_context.should_finalize = True

        assert not session.should_finalize()

    def test_should_finalize_vad_says_no(self, session):
        """Test should_finalize returns False if VAD doesn't indicate finalization."""
        session.session_state = SessionState.ACTIVE
        session.vad_context.should_finalize = False

        assert not session.should_finalize()

    def test_should_finalize_vad_says_yes(self, session):
        """Test should_finalize returns True when VAD indicates finalization."""
        session.session_state = SessionState.ACTIVE
        session.vad_context.should_finalize = True

        assert session.should_finalize()

    def test_mark_finalized(self, session):
        """Test mark_finalized."""
        session.metrics.total_audio_samples = 16000
        session.metrics.inference_count = 5

        session.mark_finalized()

        assert session.session_state == SessionState.FINALIZED

    def test_mark_closed(self, session):
        """Test mark_closed."""
        session.mark_closed()

        assert session.session_state == SessionState.CLOSED

    def test_session_state_transitions(self, session):
        """Test session state lifecycle."""
        # Start active
        assert session.session_state == SessionState.ACTIVE

        # Finalize
        session.mark_finalized()
        assert session.session_state == SessionState.FINALIZED

        # Can transition to closed from finalized
        session.mark_closed()
        assert session.session_state == SessionState.CLOSED


class TestSessionStateEnum:
    """Tests for SessionState enum."""

    def test_session_state_values(self):
        """Test all session state values exist."""
        assert SessionState.ACTIVE
        assert SessionState.FINALIZING
        assert SessionState.FINALIZED
        assert SessionState.CLOSED

    def test_session_state_string_values(self):
        """Test session state string representations."""
        assert SessionState.ACTIVE.value == "active"
        assert SessionState.FINALIZING.value == "finalizing"
        assert SessionState.FINALIZED.value == "finalized"
        assert SessionState.CLOSED.value == "closed"
