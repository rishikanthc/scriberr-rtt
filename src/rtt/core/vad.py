"""Voice Activity Detection (VAD) using Silero VAD model."""

import asyncio
from enum import Enum, auto
from typing import Optional

import numpy as np
import torch

from ..config.logging_config import get_logger
from ..utils.exceptions import ModelLoadError
from .events import VADResult

logger = get_logger(__name__)


class VADStateEnum(Enum):
    """VAD state machine states."""

    IN_SILENCE = auto()
    """No speech detected, waiting for speech to start."""

    IN_SPEECH = auto()
    """Speech detected and ongoing."""

    IN_TRAILING_SILENCE = auto()
    """Speech has ended, in trailing silence before finalization."""


class VoiceActivityDetector:
    """Voice Activity Detection using Silero VAD model.

    Implements a 3-state machine:
    - IN_SILENCE: Waiting for speech to start
    - IN_SPEECH: Speech is ongoing
    - IN_TRAILING_SILENCE: Speech ended, waiting for finalization threshold

    The detector processes audio chunks and tracks speech/silence durations
    to determine when to finalize utterances.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_threshold_ms: int = 500,
        speech_threshold: float = 0.5,
        chunk_size_ms: int = 100,
    ) -> None:
        """Initialize the Voice Activity Detector.

        Args:
            sample_rate: Audio sample rate in Hz (must be 8000 or 16000 for Silero)
            silence_threshold_ms: Silence duration before finalization (milliseconds)
            speech_threshold: Probability threshold for speech detection (0.0-1.0)
            chunk_size_ms: Size of audio chunks to process (milliseconds)

        Raises:
            ModelLoadError: If VAD model fails to load
            ValueError: If parameters are invalid
        """
        if sample_rate not in {8000, 16000}:
            raise ValueError(
                f"Silero VAD only supports 8000 or 16000 Hz, got {sample_rate}"
            )
        if silence_threshold_ms < 0:
            raise ValueError(
                f"Silence threshold must be non-negative, got {silence_threshold_ms}"
            )
        if not 0.0 <= speech_threshold <= 1.0:
            raise ValueError(
                f"Speech threshold must be in [0, 1], got {speech_threshold}"
            )
        if chunk_size_ms <= 0:
            raise ValueError(f"Chunk size must be positive, got {chunk_size_ms}")

        self.sample_rate = sample_rate
        self.silence_threshold_ms = silence_threshold_ms
        self.speech_threshold = speech_threshold
        self.chunk_size_ms = chunk_size_ms
        self.chunk_size_samples = int((chunk_size_ms / 1000.0) * sample_rate)

        # State machine
        self.state = VADStateEnum.IN_SILENCE
        self.silence_duration_ms = 0.0
        self.speech_duration_ms = 0.0

        # Silero VAD model
        self.model: Optional[torch.nn.Module] = None
        self._lock = asyncio.Lock()

        # Silero VAD requires 512 samples for 16kHz, 256 for 8kHz
        self.vad_chunk_size = 512 if sample_rate == 16000 else 256
        self.audio_buffer: np.ndarray = np.array([], dtype=np.float32)

        logger.info(
            "vad_initialized",
            sample_rate=sample_rate,
            silence_threshold_ms=silence_threshold_ms,
            speech_threshold=speech_threshold,
            chunk_size_ms=chunk_size_ms,
            vad_chunk_size=self.vad_chunk_size,
        )

    async def load_model(self) -> None:
        """Load Silero VAD model from torch hub.

        Raises:
            ModelLoadError: If model loading fails
        """
        try:
            logger.info("vad_model_loading")

            # Load Silero VAD model
            # Using torch.hub with the official Silero VAD repository
            self.model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,  # Use PyTorch model
            )

            # Set to evaluation mode
            self.model.eval()

            logger.info("vad_model_loaded", model_type="silero_vad")

        except Exception as e:
            logger.error("vad_model_load_failed", error=str(e))
            raise ModelLoadError(f"Failed to load Silero VAD model: {e}") from e

    async def process_chunk(self, audio_chunk: np.ndarray) -> VADResult:
        """Process an audio chunk and update VAD state.

        Args:
            audio_chunk: Audio samples (float32, mono) - can be any size

        Returns:
            VAD result after processing the chunk

        Raises:
            RuntimeError: If model is not loaded
        """
        if self.model is None:
            raise RuntimeError("VAD model not loaded. Call load_model() first.")

        async with self._lock:
            # Add to buffer
            self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])

            # Process all complete VAD chunks in buffer
            speech_detected = False
            chunks_processed = 0

            while len(self.audio_buffer) >= self.vad_chunk_size:
                # Extract one VAD chunk
                vad_chunk = self.audio_buffer[: self.vad_chunk_size]
                self.audio_buffer = self.audio_buffer[self.vad_chunk_size :]

                # Convert to torch tensor
                audio_tensor = torch.from_numpy(vad_chunk).float()

                # Get speech probability from model
                with torch.no_grad():
                    speech_prob = self.model(audio_tensor, self.sample_rate).item()

                # Check if speech is detected in this chunk
                if speech_prob >= self.speech_threshold:
                    speech_detected = True

                chunks_processed += 1

            # If no chunks were processed, return current state
            if chunks_processed == 0:
                return VADResult(
                    is_speech=self.state == VADStateEnum.IN_SPEECH,
                    silence_duration_ms=self.silence_duration_ms,
                    speech_duration_ms=self.speech_duration_ms,
                    should_finalize=False,
                )

            # Calculate chunk duration in milliseconds (for the original input chunk)
            chunk_duration_ms = (len(audio_chunk) / self.sample_rate) * 1000.0

            # Update state machine with aggregated result
            is_speech = speech_detected
            self._update_state_machine(is_speech, chunk_duration_ms)

            # Determine if we should finalize
            should_finalize = (
                self.state == VADStateEnum.IN_TRAILING_SILENCE
                and self.silence_duration_ms >= self.silence_threshold_ms
            )

            logger.debug(
                "vad_chunk_processed",
                speech_prob=round(speech_prob, 3),
                is_speech=is_speech,
                state=self.state.name,
                silence_ms=round(self.silence_duration_ms, 1),
                speech_ms=round(self.speech_duration_ms, 1),
                should_finalize=should_finalize,
            )

            return VADResult(
                is_speech=is_speech,
                silence_duration_ms=self.silence_duration_ms,
                speech_duration_ms=self.speech_duration_ms,
                should_finalize=should_finalize,
            )

    def _update_state_machine(self, is_speech: bool, chunk_duration_ms: float) -> None:
        """Update the VAD state machine based on speech detection.

        Args:
            is_speech: Whether speech was detected in the current chunk
            chunk_duration_ms: Duration of the processed chunk in milliseconds
        """
        if self.state == VADStateEnum.IN_SILENCE:
            if is_speech:
                # Transition to IN_SPEECH
                self.state = VADStateEnum.IN_SPEECH
                self.speech_duration_ms = chunk_duration_ms
                self.silence_duration_ms = 0.0
                logger.debug("vad_state_transition", from_state="IN_SILENCE", to_state="IN_SPEECH")
            else:
                # Stay in silence
                self.silence_duration_ms += chunk_duration_ms

        elif self.state == VADStateEnum.IN_SPEECH:
            if is_speech:
                # Continue speech
                self.speech_duration_ms += chunk_duration_ms
                self.silence_duration_ms = 0.0
            else:
                # Transition to IN_TRAILING_SILENCE
                self.state = VADStateEnum.IN_TRAILING_SILENCE
                self.silence_duration_ms = chunk_duration_ms
                logger.debug(
                    "vad_state_transition",
                    from_state="IN_SPEECH",
                    to_state="IN_TRAILING_SILENCE",
                    speech_duration_ms=round(self.speech_duration_ms, 1),
                )

        elif self.state == VADStateEnum.IN_TRAILING_SILENCE:
            if is_speech:
                # Speech resumed, go back to IN_SPEECH
                self.state = VADStateEnum.IN_SPEECH
                self.speech_duration_ms += chunk_duration_ms
                self.silence_duration_ms = 0.0
                logger.debug(
                    "vad_state_transition",
                    from_state="IN_TRAILING_SILENCE",
                    to_state="IN_SPEECH",
                )
            else:
                # Continue trailing silence
                self.silence_duration_ms += chunk_duration_ms

    async def reset(self) -> None:
        """Reset the VAD state machine to initial state.

        This should be called after finalizing an utterance.
        """
        async with self._lock:
            old_state = self.state
            self.state = VADStateEnum.IN_SILENCE
            self.silence_duration_ms = 0.0
            self.speech_duration_ms = 0.0

            logger.debug(
                "vad_reset",
                previous_state=old_state.name,
                speech_duration_ms=round(self.speech_duration_ms, 1),
            )

    def get_current_state(self) -> VADStateEnum:
        """Get the current VAD state.

        Returns:
            Current state enum value
        """
        return self.state

    def is_in_speech(self) -> bool:
        """Check if currently in speech state.

        Returns:
            True if in IN_SPEECH or IN_TRAILING_SILENCE state
        """
        return self.state in {VADStateEnum.IN_SPEECH, VADStateEnum.IN_TRAILING_SILENCE}
