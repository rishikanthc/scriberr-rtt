"""Async worker for ASR inference using Parakeet TDT models."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch

from ..config.logging_config import get_logger
from ..core.events import Hypothesis, WordTime
from ..utils.exceptions import InferenceError
from ..utils.timing import Timer
from .types import InferenceRequest, InferenceResponse, NeMoASRModel

logger = get_logger(__name__)


class ASRWorker:
    """Asynchronous worker for running ASR inference.

    This class provides an async wrapper around synchronous NeMo model inference.
    It uses asyncio.run_in_executor to run CPU-intensive inference in a thread pool,
    preventing blocking of the event loop.
    """

    def __init__(
        self,
        model: NeMoASRModel,
        max_workers: int = 1,
    ) -> None:
        """Initialize the ASR worker.

        Args:
            model: Loaded NeMo ASR model
            max_workers: Maximum number of worker threads for inference
        """
        self.model = model
        self.max_workers = max_workers
        self._executor: ThreadPoolExecutor | None = None
        self._inference_count = 0
        self._total_inference_time_ms = 0.0

    async def start(self) -> None:
        """Start the worker and initialize thread pool."""
        if self._executor is not None:
            logger.warning("Worker already started")
            return

        logger.info("Starting ASR worker", max_workers=self.max_workers)
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="asr_inference",
        )
        logger.info("ASR worker started successfully")

    async def stop(self) -> None:
        """Stop the worker and cleanup resources."""
        if self._executor is None:
            logger.warning("Worker not started")
            return

        logger.info(
            "Stopping ASR worker",
            total_inferences=self._inference_count,
            avg_inference_time_ms=round(
                self._total_inference_time_ms / max(self._inference_count, 1), 2
            ),
        )

        self._executor.shutdown(wait=True)
        self._executor = None

        logger.info("ASR worker stopped")

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        """Run async ASR inference on audio.

        Args:
            request: Inference request containing audio and metadata

        Returns:
            InferenceResponse with transcription results

        Raises:
            InferenceError: If inference fails
            RuntimeError: If worker is not started
        """
        if self._executor is None:
            raise RuntimeError("Worker not started. Call start() first.")

        # Validate request
        if request.audio.size == 0:
            logger.warning(
                "Empty audio provided",
                session_id=request.session_id,
            )
            return InferenceResponse(
                text="",
                tokens=[],
                duration_ms=0.0,
                audio_duration_s=0.0,
                session_id=request.session_id,
            )

        logger.debug(
            "Starting inference",
            session_id=request.session_id,
            audio_samples=request.audio.size,
            sample_rate=request.sample_rate,
        )

        # Calculate audio duration
        audio_duration_s = request.audio.size / request.sample_rate

        # Run inference in executor to avoid blocking event loop
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                self._executor,
                self._run_inference,
                request,
            )

            # Update statistics
            self._inference_count += 1
            self._total_inference_time_ms += result.duration_ms

            logger.debug(
                "Inference complete",
                session_id=request.session_id,
                text_length=len(result.text),
                duration_ms=round(result.duration_ms, 2),
                rtf=round(result.rtf, 3),
            )

            return result

        except Exception as e:
            logger.error(
                "Inference failed",
                session_id=request.session_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise InferenceError(f"ASR inference failed: {e}") from e

    def _run_inference(self, request: InferenceRequest) -> InferenceResponse:
        """Run synchronous inference (called in thread pool).

        Args:
            request: Inference request

        Returns:
            InferenceResponse with results

        Raises:
            Exception: If inference fails
        """
        timer = Timer()
        timer.start()

        try:
            # Prepare audio for NeMo model
            # NeMo expects a list of numpy arrays for batch processing
            audio_batch = [request.audio]

            # Run inference with no gradient tracking
            with torch.no_grad():
                # NeMo TDT models use .transcribe() method with return_hypotheses=True
                # to get detailed output including word-level alignments/timestamps
                logger.debug(
                    "calling_nemo_transcribe",
                    session_id=request.session_id,
                    batch_size=len(audio_batch),
                    return_timestamps=request.return_timestamps,
                )

                # Call transcribe with return_hypotheses=True to get detailed results
                transcriptions = self.model.transcribe(
                    audio_batch,
                    return_hypotheses=True,
                )

            # Debug: Log what NeMo returned
            if transcriptions:
                result = transcriptions[0]
                logger.info(
                    "nemo_transcription_result",
                    session_id=request.session_id,
                    result_type=type(result).__name__,
                    has_text=hasattr(result, 'text'),
                    has_word_timestamps=hasattr(result, 'word_timestamps'),
                    has_timestep=hasattr(result, 'timestep'),
                    has_y_sequence=hasattr(result, 'y_sequence'),
                    has_alignments=hasattr(result, 'alignments'),
                    result_attrs=dir(result) if hasattr(result, '__dict__') else [],
                )
                if hasattr(result, 'text'):
                    logger.info("nemo_text", text=result.text[:100] if result.text else "")
                if hasattr(result, 'words'):
                    logger.info("nemo_words", words=result.words[:5] if result.words else [])
                if hasattr(result, 'timestamp') and result.timestamp is not None:
                    logger.info("nemo_timestamp",
                               type=type(result.timestamp).__name__,
                               shape=result.timestamp.shape if hasattr(result.timestamp, 'shape') else None,
                               first_5=result.timestamp[:5].tolist() if hasattr(result.timestamp, '__getitem__') else None)
                if hasattr(result, 'alignments'):
                    logger.info("nemo_alignments",
                               type=type(result.alignments).__name__,
                               length=len(result.alignments) if result.alignments else 0,
                               first_item=result.alignments[0] if result.alignments and len(result.alignments) > 0 else None)
                if hasattr(result, 'token_duration'):
                    logger.info("nemo_token_duration",
                               type=type(result.token_duration).__name__,
                               value=result.token_duration)

            # Extract text and timestamps
            hypothesis = self._extract_hypothesis(
                transcriptions,
                request.window_start_ms,
                request.window_end_ms,
                request.return_timestamps,
            )

            # Backward compatibility: extract tokens
            tokens = []
            if hasattr(transcriptions[0], 'y_sequence'):
                tokens = list(transcriptions[0].y_sequence)

            inference_time = timer.stop()
            audio_duration_s = request.audio.size / request.sample_rate

            return InferenceResponse(
                hypothesis=hypothesis,
                text=hypothesis.text,
                tokens=tokens,
                duration_ms=inference_time * 1000.0,
                audio_duration_s=audio_duration_s,
                session_id=request.session_id,
            )

        except Exception as e:
            logger.error(
                "Inference execution error",
                session_id=request.session_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise

    def _extract_hypothesis(
        self,
        transcriptions: list,
        window_start_ms: int,
        window_end_ms: int,
        return_timestamps: bool,
    ) -> Hypothesis:
        """Extract structured hypothesis with word timestamps from NeMo output.

        For Parakeet TDT models, uses the word_alignments array which provides
        ACCURATE start/end frame indices for each word.

        Args:
            transcriptions: NeMo transcription result
            window_start_ms: Start time of decode window in session time
            window_end_ms: End time of decode window in session time
            return_timestamps: Whether to extract word timestamps

        Returns:
            Hypothesis with text and ACCURATE word timestamps in session time
        """
        # Extract text
        text = ""
        if transcriptions and len(transcriptions) > 0:
            result = transcriptions[0]
            if isinstance(result, str):
                text = result
            elif hasattr(result, 'text'):
                text = result.text
            else:
                text = str(result)

        # Extract ACCURATE word timestamps from NeMo TDT output
        words: list[WordTime] = []

        if return_timestamps and transcriptions:
            result = transcriptions[0]

            # Parakeet TDT provides word_alignments attribute with accurate word boundaries
            # Each alignment has: start_frame, end_frame, word, confidence (optional)
            if hasattr(result, 'word_alignments') and result.word_alignments:
                alignments = result.word_alignments

                # TDT model outputs 1 frame per 40ms at 16kHz (640 samples)
                # Frame duration in milliseconds
                ms_per_frame = 40.0

                logger.debug(
                    "extracting_word_alignments",
                    num_alignments=len(alignments),
                )

                for alignment in alignments:
                    # Extract frame indices and word text
                    if hasattr(alignment, 'start') and hasattr(alignment, 'end'):
                        start_frame = alignment.start
                        end_frame = alignment.end
                        word_text = alignment.word if hasattr(alignment, 'word') else str(alignment)
                    elif isinstance(alignment, (list, tuple)) and len(alignment) >= 3:
                        # Some models return [start, end, word] tuples
                        start_frame = alignment[0]
                        end_frame = alignment[1]
                        word_text = alignment[2]
                    else:
                        logger.warning("unknown_alignment_format", alignment_type=type(alignment).__name__)
                        continue

                    # Convert frames to milliseconds (relative to window start)
                    start_ms_relative = int(start_frame * ms_per_frame)
                    end_ms_relative = int(end_frame * ms_per_frame)

                    # Convert to absolute session time
                    start_ms = window_start_ms + start_ms_relative
                    end_ms = window_start_ms + end_ms_relative

                    # Ensure end >= start
                    if end_ms <= start_ms:
                        end_ms = start_ms + int(ms_per_frame)

                    # Clamp to window bounds for safety
                    start_ms = max(window_start_ms, min(start_ms, window_end_ms))
                    end_ms = max(start_ms, min(end_ms, window_end_ms))

                    # Extract confidence if available
                    conf = None
                    if hasattr(alignment, 'confidence'):
                        conf = alignment.confidence
                    elif isinstance(alignment, (list, tuple)) and len(alignment) >= 4:
                        conf = alignment[3]

                    words.append(WordTime(
                        word=word_text,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        conf=conf,
                    ))

                logger.info(
                    "word_alignments_extracted",
                    num_words=len(words),
                    first_word=words[0].word if words else None,
                    first_start_ms=words[0].start_ms if words else None,
                    first_end_ms=words[0].end_ms if words else None,
                )

            # Fallback: Try using words + timestamp tensor if word_alignments not available
            elif hasattr(result, 'words') and hasattr(result, 'timestamp'):
                logger.warning(
                    "word_alignments_unavailable_using_fallback",
                    has_words=True,
                    has_timestamp=True,
                )

                word_list = result.words
                timestamp_tensor = result.timestamp

                if word_list and timestamp_tensor is not None and len(timestamp_tensor) > 0:
                    # Frame duration
                    ms_per_frame = 40.0

                    # Convert timestamp tensor to frame indices
                    frame_indices = timestamp_tensor.tolist() if hasattr(timestamp_tensor, 'tolist') else list(timestamp_tensor)

                    # Use proportional allocation: distribute frames among words
                    num_words = len(word_list)
                    num_frames = len(frame_indices)

                    for i, word_text in enumerate(word_list):
                        # Calculate frame range for this word
                        start_frame_idx = int((i / num_words) * num_frames)
                        end_frame_idx = int(((i + 1) / num_words) * num_frames)

                        # Clamp indices
                        start_frame_idx = max(0, min(start_frame_idx, num_frames - 1))
                        end_frame_idx = max(start_frame_idx + 1, min(end_frame_idx, num_frames))

                        # Get actual frame values
                        start_frame = frame_indices[start_frame_idx]
                        end_frame = frame_indices[end_frame_idx - 1] if end_frame_idx < num_frames else frame_indices[-1]

                        # Convert to milliseconds
                        start_ms_relative = int(start_frame * ms_per_frame)
                        end_ms_relative = int(end_frame * ms_per_frame)

                        # Convert to session time
                        start_ms = window_start_ms + start_ms_relative
                        end_ms = window_start_ms + end_ms_relative

                        # Ensure end > start
                        if end_ms <= start_ms:
                            end_ms = start_ms + int(ms_per_frame)

                        words.append(WordTime(
                            word=word_text,
                            start_ms=start_ms,
                            end_ms=end_ms,
                        ))

                    logger.info(
                        "fallback_timestamps_extracted",
                        num_words=len(words),
                    )

        return Hypothesis(
            text=text,
            words=words,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
        )

    def get_stats(self) -> dict[str, Any]:
        """Get worker statistics.

        Returns:
            Dictionary with statistics
        """
        avg_inference_time_ms = 0.0
        if self._inference_count > 0:
            avg_inference_time_ms = self._total_inference_time_ms / self._inference_count

        return {
            "total_inferences": self._inference_count,
            "total_inference_time_ms": round(self._total_inference_time_ms, 2),
            "avg_inference_time_ms": round(avg_inference_time_ms, 2),
            "is_running": self._executor is not None,
        }

    async def __aenter__(self) -> "ASRWorker":
        """Async context manager entry.

        Returns:
            Self with started worker
        """
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Async context manager exit.

        Args:
            *args: Exception information (if any)
        """
        await self.stop()
