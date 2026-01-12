"""Session manager for orchestrating the real-time transcription pipeline.

This module provides the SessionManager class which coordinates all components:
- Ring buffer for audio storage
- VAD (Voice Activity Detection) for speech/silence detection
- ASR engine for transcription inference
- Token stabilizer for smoothing partial results
- Event emission for transcript updates
"""

import asyncio
import uuid
from typing import Callable, Dict, Optional, Protocol

import numpy as np

from ..config.logging_config import get_logger
from ..config.settings import Settings
from ..engines.types import InferenceRequest
from ..utils.exceptions import SessionError
from .events import Hypothesis, StabilizedOutput, TranscriptDelta, TranscriptEvent, VADResult
from .ring_buffer import RingBuffer
from .session import (
    Session,
    SessionMetrics,
    SessionState,
    StabilizerState,
    VADContext,
)

logger = get_logger(__name__)


# Type definitions for component interfaces
class VADEngine(Protocol):
    """Protocol for Voice Activity Detection engines."""

    async def process_chunk(self, audio: np.ndarray) -> VADResult:
        """Process audio chunk and return VAD state."""
        ...


class ASREngine(Protocol):
    """Protocol for Automatic Speech Recognition engines."""

    async def infer(self, request: InferenceRequest) -> Hypothesis:
        """Run inference on audio window and return hypothesis with timestamps."""
        ...


class TokenStabilizer(Protocol):
    """Protocol for timestamp-based stabilization with sample position tracking."""

    async def process_partial(self, hypothesis: Hypothesis, t_now_ms: int) -> StabilizedOutput:
        """Process partial hypothesis and return stabilized output."""
        ...

    async def finalize(self, hypothesis: Hypothesis, t_now_ms: int) -> StabilizedOutput:
        """Finalize hypothesis and return final stabilized output."""
        ...

    async def reset(self) -> None:
        """Reset stabilizer state."""
        ...

    @property
    def committed_sample_end(self) -> int:
        """Get the end sample position of the last committed word."""
        ...


EventCallback = Callable[[TranscriptEvent], None]


class SessionManager:
    """Manages transcription sessions and orchestrates the inference pipeline.

    The SessionManager coordinates all components of the real-time transcription
    system:
    1. Receives audio chunks and stores them in a ring buffer
    2. Runs a background tick loop for periodic inference
    3. Uses VAD to determine speech/silence states
    4. Invokes ASR engine for transcription
    5. Stabilizes tokens to prevent flickering
    6. Emits transcript events to registered callbacks

    The tick loop runs at a configured interval (default 100ms) and implements
    a "latest-only" backpressure policy - if inference is still running from a
    previous tick, the current tick is skipped.

    Attributes:
        settings: Application settings
        sessions: Dictionary mapping session_id to Session objects
        vad_engine: Voice activity detection engine
        asr_engine: Automatic speech recognition engine
        stabilizer: Token stabilization engine
        event_callbacks: List of callbacks for transcript events
    """

    def __init__(
        self,
        settings: Settings,
        vad_engine: VADEngine,
        asr_engine: ASREngine,
        stabilizer: TokenStabilizer,
    ):
        """Initialize the session manager.

        Args:
            settings: Application settings
            vad_engine: VAD engine for speech detection
            asr_engine: ASR engine for transcription
            stabilizer: Token stabilizer for smoothing results
        """
        self.settings = settings
        self.vad_engine = vad_engine
        self.asr_engine = asr_engine
        self.stabilizer = stabilizer

        self.sessions: Dict[str, Session] = {}
        self.event_callbacks: list[EventCallback] = []

        logger.info(
            "session_manager_initialized",
            tick_interval_ms=settings.tick_interval_ms,
            max_concurrent_sessions=settings.max_concurrent_sessions,
        )

    def register_callback(self, callback: EventCallback) -> None:
        """Register a callback for transcript events.

        Args:
            callback: Callback function to invoke on transcript updates
        """
        self.event_callbacks.append(callback)
        logger.debug("event_callback_registered", callback_count=len(self.event_callbacks))

    def unregister_callback(self, callback: EventCallback) -> None:
        """Unregister a callback.

        Args:
            callback: Callback function to remove
        """
        if callback in self.event_callbacks:
            self.event_callbacks.remove(callback)
            logger.debug(
                "event_callback_unregistered", callback_count=len(self.event_callbacks)
            )

    async def create_session(self, session_id: Optional[str] = None) -> str:
        """Create a new transcription session.

        Args:
            session_id: Optional session ID (generated if not provided)

        Returns:
            Session ID

        Raises:
            SessionError: If max concurrent sessions exceeded
        """
        if len(self.sessions) >= self.settings.max_concurrent_sessions:
            raise SessionError(
                f"Maximum concurrent sessions ({self.settings.max_concurrent_sessions}) exceeded"
            )

        if session_id is None:
            session_id = str(uuid.uuid4())

        if session_id in self.sessions:
            raise SessionError(f"Session {session_id} already exists")

        # Create ring buffer
        ring_buffer = RingBuffer(
            capacity_samples=self.settings.get_buffer_capacity_samples(),
            sample_rate=self.settings.sample_rate,
        )

        # Create session
        session = Session(
            session_id=session_id,
            ring_buffer=ring_buffer,
            sample_rate=self.settings.sample_rate,
            window_samples=self.settings.get_window_samples(),
            stability_k=self.settings.stability_k,
            vad_silence_threshold_ms=self.settings.vad_silence_ms,
        )

        self.sessions[session_id] = session

        # Start tick loop
        session.tick_task = asyncio.create_task(self._tick_loop(session_id))

        logger.info(
            "session_created",
            session_id=session_id,
            buffer_capacity_s=self.settings.max_buffer_s,
            window_s=self.settings.window_s,
        )

        return session_id

    async def on_audio_chunk(self, session_id: str, audio: np.ndarray) -> None:
        """Process incoming audio chunk for a session.

        This method:
        1. Appends audio to the ring buffer
        2. Updates VAD state based on the new audio
        3. Updates session metrics

        Args:
            session_id: Session identifier
            audio: Audio samples (float32)

        Raises:
            SessionError: If session not found or invalid
        """
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionError(f"Session {session_id} not found")

        if session.session_state == SessionState.CLOSED:
            raise SessionError(f"Session {session_id} is closed")

        # Append to ring buffer
        await session.ring_buffer.append(audio)

        # Update VAD state
        vad_state = await self.vad_engine.process_chunk(audio)
        await self._update_vad_state(session, vad_state)

        # Update metrics and session time tracking
        session.metrics.audio_chunks_received += 1
        session.metrics.total_audio_samples += len(audio)
        session.total_audio_samples_received += len(audio)

        logger.debug(
            "audio_chunk_received",
            session_id=session_id,
            chunk_samples=len(audio),
            chunk_ms=round(len(audio) / self.settings.sample_rate * 1000, 2),
            session_time_ms=session.get_session_time_ms(),
            is_speech=vad_state.is_speech,
        )

    async def _update_vad_state(self, session: Session, vad_state: VADResult) -> None:
        """Update VAD state from VAD engine output.

        Args:
            session: Session object
            vad_state: VAD state from engine
        """
        # Update session VAD context with values from VAD engine
        session.vad_context.is_speech = vad_state.is_speech
        session.vad_context.silence_duration_ms = vad_state.silence_duration_ms
        session.vad_context.speech_duration_ms = vad_state.speech_duration_ms
        session.vad_context.should_finalize = vad_state.should_finalize

        logger.debug(
            "vad_state_updated",
            session_id=session.session_id,
            is_speech=vad_state.is_speech,
            silence_ms=round(vad_state.silence_duration_ms, 1),
            speech_ms=round(vad_state.speech_duration_ms, 1),
            should_finalize=vad_state.should_finalize,
        )

    async def _tick_loop(self, session_id: str) -> None:
        """Background task that runs the tick loop for a session.

        The tick loop runs at regular intervals (tick_interval_ms) and orchestrates
        the inference pipeline. It implements backpressure by skipping ticks if
        the previous inference is still running.

        Args:
            session_id: Session identifier
        """
        logger.info("tick_loop_started", session_id=session_id)

        try:
            while True:
                session = self.sessions.get(session_id)
                if session is None:
                    logger.warning("tick_loop_session_not_found", session_id=session_id)
                    break

                if session.session_state == SessionState.CLOSED:
                    logger.info("tick_loop_session_closed", session_id=session_id)
                    break

                # Implement backpressure: skip tick if previous one is still running
                if session.tick_lock.locked():
                    logger.debug(
                        "tick_skipped_backpressure",
                        session_id=session_id,
                        tick_count=session.metrics.tick_count,
                    )
                else:
                    # Run tick
                    await self._tick(session_id)

                # Increment tick count
                session.metrics.tick_count += 1

                # Sleep until next tick
                await asyncio.sleep(self.settings.get_tick_interval_s())

        except asyncio.CancelledError:
            logger.info("tick_loop_cancelled", session_id=session_id)
        except Exception as e:
            logger.error(
                "tick_loop_error", session_id=session_id, error=str(e), exc_info=True
            )

    async def _tick(self, session_id: str) -> None:
        """Execute a single tick of the inference pipeline.

        This method orchestrates the full pipeline:
        1. Check VAD state and skip if in silence
        2. Check if should finalize based on silence threshold
        3. Extract audio window from ring buffer
        4. Run ASR inference
        5. Stabilize tokens
        6. Emit transcript event if new tokens committed
        7. Finalize and reset if silence threshold exceeded

        Args:
            session_id: Session identifier
        """
        session = self.sessions.get(session_id)
        if session is None:
            return

        # Skip if previous tick is still running (backpressure handling)
        if session.tick_lock.locked():
            logger.debug(
                "tick_skipped_locked",
                session_id=session_id,
                tick_count=session.metrics.tick_count,
            )
            return

        async with session.tick_lock:
            try:
                # 1. Check VAD state - skip inference if in silence
                if session.is_in_silence():
                    logger.debug(
                        "tick_skipped_silence",
                        session_id=session_id,
                        tick_count=session.metrics.tick_count,
                    )

                    # Check if should finalize
                    if session.should_finalize():
                        await self._finalize_session(session)
                    return

                # 2. Determine decode window size and check buffer
                decode_window_samples = int(
                    self.settings.decode_window_s * self.settings.sample_rate
                )
                if session.ring_buffer.get_available_samples() < decode_window_samples:
                    logger.debug(
                        "tick_skipped_insufficient_audio",
                        session_id=session_id,
                        available=session.ring_buffer.get_available_samples(),
                        required=decode_window_samples,
                    )
                    return

                # 3. Get current session time
                t_now_ms = session.get_session_time_ms()
                window_start_ms = t_now_ms - int(self.settings.decode_window_s * 1000)

                # 4. Extract audio window
                audio_window = await session.ring_buffer.get_latest_window(
                    decode_window_samples
                )

                # 5. Run ASR inference with timestamp request
                session.metrics.inference_count += 1
                try:
                    # Create inference request with timing information
                    request = InferenceRequest(
                        audio=audio_window,
                        sample_rate=self.settings.sample_rate,
                        window_start_ms=window_start_ms,
                        window_end_ms=t_now_ms,
                        session_id=session_id,
                        return_timestamps=True,
                    )

                    hypothesis = await self.asr_engine.infer(request)
                    session.metrics.inference_success_count += 1

                    logger.debug(
                        "inference_completed",
                        session_id=session_id,
                        word_count=len(hypothesis.words),
                        text_length=len(hypothesis.text),
                        inference_count=session.metrics.inference_count,
                    )

                except Exception as e:
                    session.metrics.inference_error_count += 1
                    logger.error(
                        "inference_error",
                        session_id=session_id,
                        error=str(e),
                        exc_info=True,
                    )
                    return

                # 6. Stabilize using timestamp-based algorithm
                output = await self.stabilizer.process_partial(hypothesis, t_now_ms)

                # Update session state from stabilized output
                session.committed_words = output.stable_words
                session.unstable_words = output.unstable_words
                session.last_decode_words = hypothesis.words

                # Backward compatibility: update old state
                session.stabilizer_state.committed_tokens = output.stable_text.split()
                session.stabilizer_state.unstable_tokens = output.unstable_text.split()

                # 7. Emit event if text changed
                full_text = output.get_full_text()
                if full_text != session.last_emit_text:
                    session.last_emit_text = full_text
                    await self._emit_stabilized_event(session, output)

            except Exception as e:
                logger.error(
                    "tick_error", session_id=session_id, error=str(e), exc_info=True
                )

    async def _finalize_session(self, session: Session) -> None:
        """Finalize a session after silence threshold is exceeded.

        This commits all remaining words and emits a final event.

        Args:
            session: Session to finalize
        """
        logger.info(
            "finalizing_session",
            session_id=session.session_id,
            silence_duration_ms=round(session.vad_context.silence_duration_ms, 1),
        )

        # Optionally add tail padding (brief delay before finalizing)
        if self.settings.tail_pad_ms > 0:
            await asyncio.sleep(self.settings.tail_pad_ms / 1000.0)

        # Get current session time
        t_now_ms = session.get_session_time_ms()

        # Determine decode window for finalization (potentially longer)
        decode_window_samples = int(
            self.settings.decode_window_s * self.settings.sample_rate
        )

        # Get final audio window and run inference if we have enough audio
        if session.ring_buffer.get_available_samples() >= decode_window_samples:
            window_start_ms = t_now_ms - int(self.settings.decode_window_s * 1000)
            audio_window = await session.ring_buffer.get_latest_window(
                decode_window_samples
            )

            try:
                # Create inference request for finalization
                request = InferenceRequest(
                    audio=audio_window,
                    sample_rate=self.settings.sample_rate,
                    window_start_ms=window_start_ms,
                    window_end_ms=t_now_ms,
                    session_id=session.session_id,
                    return_timestamps=True,
                )

                hypothesis = await self.asr_engine.infer(request)

                # Finalize with stabilizer (horizon = 0, commit everything)
                output = await self.stabilizer.finalize(hypothesis, t_now_ms)

            except Exception as e:
                logger.error(
                    "finalization_inference_error",
                    session_id=session.session_id,
                    error=str(e),
                )
                # Create final output from current state
                output = StabilizedOutput(
                    stable_words=session.committed_words + session.unstable_words,
                    unstable_words=[],
                    stable_text=" ".join(w.word for w in (session.committed_words + session.unstable_words)),
                    unstable_text="",
                    is_final=True,
                )
        else:
            # No additional inference, just commit what we have
            output = StabilizedOutput(
                stable_words=session.committed_words + session.unstable_words,
                unstable_words=[],
                stable_text=" ".join(w.word for w in (session.committed_words + session.unstable_words)),
                unstable_text="",
                is_final=True,
            )

        # Update session state
        session.committed_words = output.stable_words
        session.unstable_words = []

        # Backward compatibility
        session.stabilizer_state.committed_tokens = output.stable_text.split()
        session.stabilizer_state.unstable_tokens = []

        # Emit final event
        await self._emit_stabilized_event(session, output)

        # Mark session as finalized
        session.mark_finalized()

        # Reset for potential continuation
        await self._reset_session_state(session)

    async def _reset_session_state(self, session: Session) -> None:
        """Reset session state after finalization.

        This allows the session to continue processing new audio.

        Args:
            session: Session to reset
        """
        # Clear ring buffer
        await session.ring_buffer.clear()

        # Reset VAD state
        session.vad_context = VADContext()

        # Reset stabilizer
        await self.stabilizer.reset()

        # Reset stabilizer state
        session.stabilizer_state = StabilizerState()

        # Set state back to active
        session.session_state = SessionState.ACTIVE

        logger.debug("session_state_reset", session_id=session.session_id)

    async def _emit_stabilized_event(self, session: Session, output: StabilizedOutput) -> None:
        """Emit a transcript event from stabilized output.

        Converts StabilizedOutput to TranscriptDelta for backward compatibility
        and emits to all registered callbacks.

        Args:
            session: Session object
            output: Stabilized output from timestamp-based stabilizer
        """
        # Convert to TranscriptDelta for backward compatibility
        delta = TranscriptDelta(
            committed_tokens=output.stable_text.split() if output.stable_text else [],
            unstable_tokens=output.unstable_text.split() if output.unstable_text else [],
            is_final=output.is_final,
        )

        # Emit using existing method
        await self._emit_event(session, delta)

    async def _emit_event(self, session: Session, delta: TranscriptDelta) -> None:
        """Emit a transcript event to all registered callbacks.

        The emitted delta includes the cumulative transcript (all previously finalized
        utterances) prepended to the current delta's committed tokens. This ensures
        the client sees the full cumulative transcript building up over time.

        Args:
            session: Session object
            delta: Transcript delta to emit (for current utterance only)
        """
        # Create a new delta with cumulative transcript prepended
        cumulative_committed = session.cumulative_transcript + delta.committed_tokens

        # Create modified delta with cumulative text
        cumulative_delta = TranscriptDelta(
            committed_tokens=cumulative_committed,
            unstable_tokens=delta.unstable_tokens,
            is_final=delta.is_final,
        )

        # If this is a final event, update the session's cumulative transcript
        if delta.is_final and delta.committed_tokens:
            session.cumulative_transcript.extend(delta.committed_tokens)
            logger.info(
                "cumulative_transcript_updated",
                session_id=session.session_id,
                total_tokens=len(session.cumulative_transcript),
                new_tokens=len(delta.committed_tokens),
            )

        event = TranscriptEvent(
            delta=cumulative_delta,
            timestamp_ms=session.metrics.tick_count * self.settings.tick_interval_ms,
            session_id=session.session_id,
        )

        session.metrics.events_emitted += 1

        logger.debug(
            "event_emitted",
            session_id=session.session_id,
            is_final=delta.is_final,
            committed_count=len(cumulative_delta.committed_tokens),
            unstable_count=len(cumulative_delta.unstable_tokens),
        )

        # Invoke callbacks
        for callback in self.event_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(
                    "event_callback_error",
                    session_id=session.session_id,
                    error=str(e),
                    exc_info=True,
                )

    async def cleanup_session(self, session_id: str) -> None:
        """Clean up and remove a session.

        This stops the tick loop, clears resources, and removes the session.

        Args:
            session_id: Session identifier

        Raises:
            SessionError: If session not found
        """
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionError(f"Session {session_id} not found")

        # Cancel tick task
        if session.tick_task is not None:
            session.tick_task.cancel()
            try:
                await session.tick_task
            except asyncio.CancelledError:
                pass

        # Clear ring buffer
        await session.ring_buffer.clear()

        # Mark as closed
        session.mark_closed()

        # Remove from sessions dict
        del self.sessions[session_id]

        logger.info(
            "session_cleaned_up",
            session_id=session_id,
            duration_s=round(session.get_duration_s(), 2),
            inference_count=session.metrics.inference_count,
            events_emitted=session.metrics.events_emitted,
        )

    async def cleanup_all_sessions(self) -> None:
        """Clean up all active sessions."""
        session_ids = list(self.sessions.keys())
        for session_id in session_ids:
            await self.cleanup_session(session_id)

        logger.info("all_sessions_cleaned_up", count=len(session_ids))

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID.

        Args:
            session_id: Session identifier

        Returns:
            Session object or None if not found
        """
        return self.sessions.get(session_id)

    def get_active_session_count(self) -> int:
        """Get count of active sessions.

        Returns:
            Number of active sessions
        """
        return len(self.sessions)
