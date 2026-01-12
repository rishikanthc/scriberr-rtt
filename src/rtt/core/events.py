"""Event types for real-time transcription pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class WordTime:
    """Represents a single word with timing information.

    Timestamps are in session time (milliseconds from session start).
    """

    word: str
    """The word text."""

    start_ms: int
    """Start time in milliseconds from session start."""

    end_ms: int
    """End time in milliseconds from session start."""

    conf: Optional[float] = None
    """Optional confidence score (0.0-1.0)."""

    def __repr__(self) -> str:
        """String representation of WordTime."""
        if self.conf is not None:
            return f"WordTime('{self.word}', {self.start_ms}-{self.end_ms}ms, conf={self.conf:.2f})"
        return f"WordTime('{self.word}', {self.start_ms}-{self.end_ms}ms)"


@dataclass(frozen=True)
class Hypothesis:
    """Represents an ASR inference result with word timestamps.

    All timestamps are in session time (milliseconds from session start).
    """

    text: str
    """Full transcript text."""

    words: list[WordTime]
    """List of words with timing information, in chronological order."""

    window_start_ms: int
    """Start time of the decode window in session time."""

    window_end_ms: int
    """End time of the decode window in session time (typically t_now_ms)."""

    def __repr__(self) -> str:
        """String representation of Hypothesis."""
        return (
            f"Hypothesis(text='{self.text[:50]}...', "
            f"words={len(self.words)}, "
            f"window={self.window_start_ms}-{self.window_end_ms}ms)"
        )


@dataclass(frozen=True)
class StabilizedOutput:
    """Result from timestamp-based stabilization.

    Contains both stable (committed) and unstable words with text representations.
    """

    stable_words: list[WordTime]
    """Words that have been committed (won't change)."""

    unstable_words: list[WordTime]
    """Words that are still provisional (may change)."""

    stable_text: str
    """Committed transcript text."""

    unstable_text: str
    """Provisional transcript text."""

    is_final: bool = False
    """Whether this is the final output for the current utterance."""

    def get_full_text(self) -> str:
        """Get the full transcript text (stable + unstable).

        Returns:
            Full transcript as a single string
        """
        if self.stable_text and self.unstable_text:
            return f"{self.stable_text} {self.unstable_text}"
        return self.stable_text + self.unstable_text

    def __repr__(self) -> str:
        """String representation of StabilizedOutput."""
        return (
            f"StabilizedOutput(stable={len(self.stable_words)} words, "
            f"unstable={len(self.unstable_words)} words, is_final={self.is_final})"
        )


@dataclass
class TranscriptDelta:
    """Represents a delta update to the transcript.

    The delta contains both committed tokens (stable, won't change) and
    unstable tokens (may change in future updates).
    """

    committed_tokens: list[str]
    """Tokens that have been stabilized and won't change."""

    unstable_tokens: list[str]
    """Tokens that are not yet stable and may change in future updates."""

    is_final: bool = False
    """Whether this is the final transcript for the current utterance."""

    def get_full_text(self) -> str:
        """Get the full transcript text (committed + unstable).

        Returns:
            Full transcript as a single string
        """
        return " ".join(self.committed_tokens + self.unstable_tokens)

    def get_committed_text(self) -> str:
        """Get only the committed (stable) transcript text.

        Returns:
            Committed transcript as a single string
        """
        return " ".join(self.committed_tokens)

    def __repr__(self) -> str:
        """String representation of TranscriptDelta."""
        return (
            f"TranscriptDelta(committed={self.committed_tokens}, "
            f"unstable={self.unstable_tokens}, is_final={self.is_final})"
        )


@dataclass
class TranscriptEvent:
    """Event emitted when transcript is updated.

    This is the main event type that flows through the transcription pipeline.
    """

    delta: TranscriptDelta
    """The transcript delta update."""

    timestamp_ms: float
    """Timestamp when the event was created (milliseconds)."""

    session_id: Optional[str] = None
    """Optional session identifier for multi-session scenarios."""

    metadata: Optional[dict[str, str]] = None
    """Optional metadata associated with the event."""

    def __repr__(self) -> str:
        """String representation of TranscriptEvent."""
        return (
            f"TranscriptEvent(delta={self.delta}, timestamp_ms={self.timestamp_ms}, "
            f"session_id={self.session_id})"
        )


@dataclass
class VADResult:
    """Represents the result of Voice Activity Detection processing.

    Used by the VAD state machine to communicate detection results.
    """

    is_speech: bool
    """Whether speech is currently detected."""

    silence_duration_ms: float
    """Duration of current silence in milliseconds."""

    speech_duration_ms: float
    """Duration of current speech segment in milliseconds."""

    should_finalize: bool = False
    """Whether the current segment should be finalized."""

    def __repr__(self) -> str:
        """String representation of VADResult."""
        return (
            f"VADResult(is_speech={self.is_speech}, "
            f"silence_ms={self.silence_duration_ms:.1f}, "
            f"speech_ms={self.speech_duration_ms:.1f}, "
            f"should_finalize={self.should_finalize})"
        )
