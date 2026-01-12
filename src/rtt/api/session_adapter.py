"""Simple session adapter for WebSocket transcription."""

import asyncio
import time
from typing import Callable

import numpy as np

from ..config.logging_config import get_logger
from ..config.settings import Settings
from ..engines.asr import ASREngine
from ..core.ring_buffer import RingBuffer

logger = get_logger(__name__)


class SimpleTranscriptionSession:
    """Simple transcription session for WebSocket connections.

    This is a lightweight session implementation that works with the WebSocket handler.
    """

    def __init__(
        self,
        session_id: str,
        settings: Settings,
        asr_engine: ASREngine,
        on_partial: Callable[[str, str, int], None],
        on_final: Callable[[str, int], None],
    ) -> None:
        """Initialize session.

        Args:
            session_id: Session identifier
            settings: Application settings
            asr_engine: ASR engine
            on_partial: Callback for partial transcripts (text, unstable, timestamp_ms)
            on_final: Callback for final transcripts (text, timestamp_ms)
        """
        self.session_id = session_id
        self.settings = settings
        self.asr_engine = asr_engine
        self.on_partial = on_partial
        self.on_final = on_final

        # Audio buffer
        self.ring_buffer = RingBuffer(
            capacity_samples=settings.get_buffer_capacity_samples(),
            sample_rate=settings.sample_rate,
        )

        # State
        self.start_time = time.time()
        self.is_running = False
        self.tick_task: asyncio.Task[None] | None = None

        # Transcription state
        self.committed_text = ""
        self.last_transcription = ""
        self.token_stability_count = 0
        self.silence_start_ms: int | None = None

    async def start(self) -> None:
        """Start the session."""
        if self.is_running:
            return

        self.is_running = True
        self.start_time = time.time()

        # Start tick loop
        self.tick_task = asyncio.create_task(self._tick_loop())

        logger.info("simple_session_started", session_id=self.session_id)

    async def add_audio(self, audio_bytes: bytes) -> None:
        """Add audio to the session.

        Args:
            audio_bytes: PCM float32 audio bytes
        """
        if not self.is_running:
            return

        # Convert to numpy array
        audio = np.frombuffer(audio_bytes, dtype=np.float32)

        # Add to buffer
        await self.ring_buffer.append(audio)

    async def stop(self) -> None:
        """Stop the session."""
        if not self.is_running:
            return

        self.is_running = False

        # Cancel tick task
        if self.tick_task and not self.tick_task.done():
            self.tick_task.cancel()
            try:
                await self.tick_task
            except asyncio.CancelledError:
                pass

        # Send final if we have text
        if self.committed_text.strip():
            timestamp_ms = self._get_timestamp_ms()
            self.on_final(self.committed_text.strip(), timestamp_ms)

        logger.info("simple_session_stopped", session_id=self.session_id)

    async def _tick_loop(self) -> None:
        """Tick loop for periodic inference."""
        tick_interval_s = self.settings.get_tick_interval_s()

        while self.is_running:
            try:
                await asyncio.sleep(tick_interval_s)
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "tick_error",
                    session_id=self.session_id,
                    error=str(e),
                    exc_info=True,
                )

    async def _tick(self) -> None:
        """Execute one tick."""
        # Get audio window
        window_samples = self.settings.get_window_samples()
        audio = await self.ring_buffer.get_latest_window(window_samples)

        if len(audio) == 0:
            return

        # Run inference
        transcription = await self.asr_engine.transcribe(audio)

        # Check stability
        if transcription == self.last_transcription:
            self.token_stability_count += 1
        else:
            self.token_stability_count = 0
            self.last_transcription = transcription

        # Commit if stable
        if self.token_stability_count >= self.settings.stability_k:
            if transcription and transcription != self.committed_text:
                self.committed_text = transcription
                self.token_stability_count = 0

        # Check silence
        timestamp_ms = self._get_timestamp_ms()
        current_text = transcription.strip()

        if not current_text:
            # Silence
            if self.silence_start_ms is None:
                self.silence_start_ms = timestamp_ms
            elif timestamp_ms - self.silence_start_ms >= self.settings.vad_silence_ms:
                # Finalize
                if self.committed_text.strip():
                    self.on_final(self.committed_text.strip(), timestamp_ms)
                    self.committed_text = ""
                    self.last_transcription = ""
                    self.silence_start_ms = None
        else:
            # Speech
            self.silence_start_ms = None

        # Send partial
        if self.token_stability_count >= self.settings.stability_k:
            self.on_partial(self.committed_text, "", timestamp_ms)
        else:
            self.on_partial(self.committed_text, transcription, timestamp_ms)

    def _get_timestamp_ms(self) -> int:
        """Get timestamp in milliseconds since session start."""
        return int((time.time() - self.start_time) * 1000)
