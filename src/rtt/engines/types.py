"""Type definitions for ASR engine components."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..core.events import Hypothesis


@dataclass
class InferenceRequest:
    """Request for ASR inference.

    Attributes:
        audio: Audio samples as numpy array (float32, shape: [samples])
        sample_rate: Sample rate of the audio in Hz
        window_start_ms: Start time of the audio window in session time (milliseconds)
        window_end_ms: End time of the audio window in session time (milliseconds)
        session_id: Optional session identifier for logging/tracking
        return_timestamps: Whether to return word timestamps (default: True)
    """

    audio: np.ndarray
    sample_rate: int
    window_start_ms: int
    window_end_ms: int
    session_id: str | None = None
    return_timestamps: bool = True

    def __post_init__(self) -> None:
        """Validate the inference request."""
        if self.audio.dtype != np.float32:
            raise ValueError(f"Audio must be float32, got {self.audio.dtype}")

        if len(self.audio.shape) != 1:
            raise ValueError(f"Audio must be 1D array, got shape {self.audio.shape}")

        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {self.sample_rate}")


@dataclass
class InferenceResponse:
    """Response from ASR inference.

    Attributes:
        hypothesis: Structured hypothesis with words and timestamps
        text: Transcribed text (for backward compatibility)
        tokens: List of token IDs from the model (deprecated)
        duration_ms: Inference time in milliseconds
        audio_duration_s: Duration of the input audio in seconds
        session_id: Session identifier (if provided in request)
        rtf: Real-time factor (inference_time / audio_duration)
    """

    hypothesis: Hypothesis
    text: str  # Backward compatibility
    tokens: list[int]  # Deprecated
    duration_ms: float
    audio_duration_s: float
    session_id: str | None = None

    @property
    def rtf(self) -> float:
        """Calculate real-time factor (RTF).

        RTF = inference_time / audio_duration
        RTF < 1.0 means faster than real-time
        RTF > 1.0 means slower than real-time

        Returns:
            Real-time factor
        """
        if self.audio_duration_s <= 0:
            return 0.0
        return (self.duration_ms / 1000.0) / self.audio_duration_s


@dataclass
class ModelInfo:
    """Information about the loaded ASR model.

    Attributes:
        model_name: Name/path of the model
        device: Device where model is loaded (cuda/cpu)
        num_params: Number of model parameters
        vocab_size: Size of the vocabulary
        sample_rate: Expected sample rate for audio
    """

    model_name: str
    device: str
    num_params: int | None = None
    vocab_size: int | None = None
    sample_rate: int = 16000


# Type alias for the NeMo model (actual type depends on nemo_toolkit)
NeMoASRModel = Any  # Will be nemo.collections.asr.models.EncDecRNNTBPEModel
TorchDevice = torch.device
