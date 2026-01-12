"""Session state management for real-time transcription.

This module defines the Session dataclass which encapsulates all state
required for a single transcription session.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np

from ..config.logging_config import get_logger
from .events import WordTime
from .ring_buffer import RingBuffer

logger = get_logger(__name__)


class SessionState(Enum):
    """Session lifecycle states."""

    ACTIVE = "active"  # Session is actively processing audio
    FINALIZING = "finalizing"  # Session detected silence, preparing to finalize
    FINALIZED = "finalized"  # Session has been finalized
    CLOSED = "closed"  # Session has been closed and cleaned up


@dataclass
class VADContext:
    """Voice Activity Detection context and state.

    This tracks the internal state of VAD for the session, including
    speech/silence durations and when finalization should occur.
    """

    is_speech: bool = False  # Currently detecting speech
    silence_duration_ms: float = 0.0  # Duration of current silence
    speech_duration_ms: float = 0.0  # Duration of current speech segment
    should_finalize: bool = False  # Whether to finalize based on silence threshold


@dataclass
class StabilizerState:
    """Token stabilization state.

    This is kept for backward compatibility but may not be needed
    if using the TranscriptStabilizer class directly.
    """

    committed_tokens: list[str] = field(default_factory=list)
    unstable_tokens: list[str] = field(default_factory=list)


@dataclass
class SessionMetrics:
    """Session metrics and statistics."""

    created_at: datetime = field(default_factory=datetime.utcnow)
    audio_chunks_received: int = 0
    total_audio_samples: int = 0
    inference_count: int = 0
    inference_success_count: int = 0
    inference_error_count: int = 0
    events_emitted: int = 0
    tick_count: int = 0


@dataclass
class Session:
    """Complete session state for a real-time transcription session.

    This dataclass encapsulates all state needed to manage a transcription session,
    including the ring buffer, VAD state, stabilizer state, and metrics.

    Attributes:
        session_id: Unique identifier for this session
        ring_buffer: Circular audio buffer for streaming audio
        vad_context: Voice activity detection state
        stabilizer_state: Token stabilization state
        session_state: Current lifecycle state of the session
        metrics: Session metrics and statistics
        tick_task: Background asyncio task running the tick loop
        tick_lock: Lock to prevent concurrent tick execution
        sample_rate: Audio sample rate in Hz
        window_samples: Inference window size in samples
        stability_k: Number of consistent observations needed for token commitment
        vad_silence_threshold_ms: Silence duration threshold for finalization
    """

    session_id: str
    ring_buffer: RingBuffer
    vad_context: VADContext = field(default_factory=VADContext)
    stabilizer_state: StabilizerState = field(default_factory=StabilizerState)
    session_state: SessionState = SessionState.ACTIVE
    metrics: SessionMetrics = field(default_factory=SessionMetrics)
    tick_task: Optional[asyncio.Task] = None
    tick_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # Configuration (from settings)
    sample_rate: int = 16000
    window_samples: int = 32000
    stability_k: int = 3
    vad_silence_threshold_ms: int = 500

    # Cumulative transcript across all utterances (backward compatibility)
    cumulative_transcript: list[str] = field(default_factory=list)
    """Cumulative transcript tokens across all utterances in this session (deprecated)."""

    # Timestamp-based state
    committed_words: list[WordTime] = field(default_factory=list)
    """Committed transcript in time domain - monotonically increasing end_ms."""

    unstable_words: list[WordTime] = field(default_factory=list)
    """Unstable tail words from most recent decode (not committed yet)."""

    last_decode_words: list[WordTime] = field(default_factory=list)
    """Last hypothesis word list for alignment and tracking."""

    last_emit_text: str = ""
    """Last full emitted text (stable + unstable) for churn control."""

    total_audio_samples_received: int = 0
    """Total audio samples received from session start (for session time calculation)."""

    def get_duration_s(self) -> float:
        """Get total duration of audio received in session.

        Returns:
            Duration in seconds
        """
        return self.metrics.total_audio_samples / self.sample_rate

    def get_session_time_ms(self) -> int:
        """Get current session time in milliseconds.

        Session time is calculated from total audio samples received.
        This is the canonical clock for timestamp normalization.

        Returns:
            Current session time in milliseconds
        """
        return int((self.total_audio_samples_received / self.sample_rate) * 1000)

    def get_committed_text(self) -> str:
        """Get committed (stable) transcript text.

        Returns:
            Committed transcript as a single string
        """
        return " ".join(self.stabilizer_state.committed_tokens)

    def get_partial_text(self) -> str:
        """Get partial (uncommitted) transcript text.

        Returns:
            Full transcript including committed and unstable tokens
        """
        all_tokens = (
            self.stabilizer_state.committed_tokens
            + self.stabilizer_state.unstable_tokens
        )
        return " ".join(all_tokens)

    def is_in_speech(self) -> bool:
        """Check if VAD currently detects speech.

        Returns:
            True if in speech state
        """
        return self.vad_context.is_speech

    def is_in_silence(self) -> bool:
        """Check if VAD currently detects silence.

        Returns:
            True if in silence state
        """
        return not self.vad_context.is_speech

    def should_finalize(self) -> bool:
        """Check if session should be finalized based on VAD silence threshold.

        Returns:
            True if VAD indicates finalization should occur
        """
        if self.session_state != SessionState.ACTIVE:
            return False

        return self.vad_context.should_finalize

    def mark_finalized(self) -> None:
        """Mark session as finalized."""
        self.session_state = SessionState.FINALIZED
        logger.info(
            "session_finalized",
            session_id=self.session_id,
            duration_s=round(self.get_duration_s(), 2),
            inference_count=self.metrics.inference_count,
        )

    def mark_closed(self) -> None:
        """Mark session as closed."""
        self.session_state = SessionState.CLOSED
        logger.info(
            "session_closed",
            session_id=self.session_id,
        )
