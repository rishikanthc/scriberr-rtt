"""ASR engine for real-time transcription using NVIDIA Parakeet TDT."""

import asyncio
from typing import Protocol

import numpy as np

from ..config.logging_config import get_logger
from ..config.settings import Settings
from ..core.events import Hypothesis
from .asr_worker import ASRWorker
from .model_loader import ParakeetModelLoader
from .types import InferenceRequest, NeMoASRModel

logger = get_logger(__name__)


class TranscriptionResult(Protocol):
    """Protocol for transcription results."""

    text: str
    is_final: bool


class ASREngine:
    """ASR engine interface for real-time transcription using Parakeet TDT.

    This engine integrates the model loader and ASR worker to provide
    a high-level interface for real-time transcription.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize ASR engine.

        Args:
            settings: Application settings
        """
        self.settings = settings
        self.model_name = settings.model_name
        self.device = settings.get_device()
        self.sample_rate = settings.sample_rate

        # Initialize model loader
        self.model_loader = ParakeetModelLoader(
            model_name=self.model_name,
            device=str(self.device),
            cache_dir=settings.cache_dir,
        )

        # Worker will be initialized in initialize()
        self.worker: ASRWorker | None = None
        self._model: NeMoASRModel | None = None

        logger.info(
            "asr_engine_initializing",
            model_name=self.model_name,
            device=str(self.device),
            sample_rate=self.sample_rate,
        )

    async def initialize(self) -> None:
        """Initialize the ASR model and worker.

        This loads the Parakeet TDT model and starts the inference worker.
        """
        logger.info("asr_engine_loading_model", model_name=self.model_name)

        # Load model in executor to avoid blocking
        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(None, self.model_loader.load)

        # Create and start worker
        self.worker = ASRWorker(
            model=self._model,
            max_workers=self.settings.max_concurrent_sessions,
        )
        await self.worker.start()

        logger.info(
            "asr_engine_ready",
            model_info=self.model_loader.get_model_info().__dict__,
        )

    async def infer(self, request: InferenceRequest) -> Hypothesis:
        """Run inference and return hypothesis with timestamps.

        Args:
            request: Inference request with audio and timing information

        Returns:
            Hypothesis with text and word timestamps

        Raises:
            RuntimeError: If engine not initialized
        """
        if self.worker is None:
            raise RuntimeError("ASR engine not initialized. Call initialize() first.")

        # Run inference
        response = await self.worker.infer(request)

        # Return hypothesis
        return response.hypothesis

    async def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio chunk using Parakeet TDT.

        Args:
            audio: Audio samples (float32, shape: [samples])

        Returns:
            Transcribed text

        Raises:
            RuntimeError: If engine not initialized
        """
        tokens = await self.infer(audio)
        return " ".join(tokens)

    async def shutdown(self) -> None:
        """Shutdown ASR engine and release resources."""
        logger.info("asr_engine_shutting_down")

        # Stop worker
        if self.worker is not None:
            await self.worker.stop()
            self.worker = None

        # Unload model
        if self.model_loader.is_loaded:
            # Run in executor to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self.model_loader.unload)

        self._model = None

        logger.info("asr_engine_shutdown_complete")


class MockASREngine(ASREngine):
    """Mock ASR engine for testing that returns realistic transcriptions."""

    def __init__(self, settings: Settings) -> None:
        """Initialize mock ASR engine."""
        super().__init__(settings)
        self.transcription_counter = 0

    async def initialize(self) -> None:
        """Initialize mock engine (no-op)."""
        logger.info("mock_asr_engine_ready")

    async def transcribe(self, audio: np.ndarray) -> str:
        """Generate mock transcription.

        Args:
            audio: Audio samples

        Returns:
            Mock transcription text
        """
        duration_s = len(audio) / self.sample_rate

        if duration_s < 0.5:
            return ""

        # Simulate realistic transcription
        self.transcription_counter += 1

        mock_phrases = [
            "Hello world",
            "This is a test",
            "Real time transcription",
            "Working great",
            "Testing the system",
        ]

        phrase = mock_phrases[self.transcription_counter % len(mock_phrases)]
        return phrase
