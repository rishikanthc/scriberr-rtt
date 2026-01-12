"""Model loader for Parakeet TDT ASR models using NeMo."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config.logging_config import get_logger
from ..utils.exceptions import ModelLoadError
from ..utils.timing import Timer
from .types import ModelInfo, NeMoASRModel, TorchDevice

logger = get_logger(__name__)


class ParakeetModelLoader:
    """Loader for NVIDIA Parakeet TDT models using NeMo framework.

    This class handles:
    - Model downloading and caching
    - Device placement (CPU/GPU)
    - Model warm-up for optimal inference performance
    - Error handling and logging
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        cache_dir: Path | None = None,
    ) -> None:
        """Initialize the model loader.

        Args:
            model_name: Model name or path (e.g., 'nvidia/parakeet-tdt-0.6b')
            device: Device for inference ('cuda' or 'cpu')
            cache_dir: Optional cache directory for model files

        Raises:
            ValueError: If device is invalid
        """
        self.model_name = model_name
        self.device_str = device.lower()
        self.cache_dir = cache_dir

        if self.device_str not in {"cuda", "cpu"}:
            raise ValueError(f"Device must be 'cuda' or 'cpu', got '{self.device_str}'")

        # Validate CUDA availability
        if self.device_str == "cuda" and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested but not available, falling back to CPU",
                device=self.device_str,
            )
            self.device_str = "cpu"

        self.device: TorchDevice = torch.device(self.device_str)
        self._model: NeMoASRModel | None = None
        self._model_info: ModelInfo | None = None

    def load(self) -> NeMoASRModel:
        """Load the Parakeet TDT model.

        Returns:
            Loaded NeMo ASR model

        Raises:
            ModelLoadError: If model loading fails
        """
        if self._model is not None:
            logger.info("Model already loaded, returning cached instance")
            return self._model

        timer = Timer()
        timer.start()

        try:
            logger.info(
                "Loading Parakeet TDT model",
                model_name=self.model_name,
                device=self.device_str,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )

            # Import NeMo here to avoid import-time dependencies
            try:
                import nemo.collections.asr as nemo_asr
            except ImportError as e:
                raise ModelLoadError(
                    "Failed to import NeMo ASR module. "
                    "Please ensure nemo_toolkit[asr] is installed."
                ) from e

            # Suppress NeMo warnings during model loading
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)

                # Load the model using NeMo's from_pretrained
                # Parakeet TDT models use EncDecRNNTBPEModel
                try:
                    self._model = nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(
                        model_name=self.model_name,
                        map_location=self.device,
                    )
                except Exception as e:
                    # Fallback: try loading as a general ASR model
                    logger.warning(
                        "Failed to load as EncDecRNNTBPEModel, trying ASRModel",
                        error=str(e),
                    )
                    try:
                        self._model = nemo_asr.models.ASRModel.from_pretrained(
                            model_name=self.model_name,
                            map_location=self.device,
                        )
                    except Exception as fallback_error:
                        raise ModelLoadError(
                            f"Failed to load model '{self.model_name}' with both "
                            f"EncDecRNNTBPEModel and ASRModel: {fallback_error}"
                        ) from fallback_error

            # Set model to evaluation mode
            self._model.eval()

            # Move model to target device (if not already there)
            if hasattr(self._model, "to"):
                self._model = self._model.to(self.device)

            # Disable gradients for inference
            if hasattr(self._model, "requires_grad_"):
                self._model.requires_grad_(False)

            # Extract model information
            self._model_info = self._extract_model_info()

            load_time = timer.stop()

            logger.info(
                "Model loaded successfully",
                model_name=self.model_name,
                device=self.device_str,
                load_time_s=round(load_time, 2),
                num_params=self._model_info.num_params,
                vocab_size=self._model_info.vocab_size,
            )

            # Perform warm-up inference
            self._warmup()

            return self._model

        except ModelLoadError:
            raise
        except Exception as e:
            logger.error(
                "Unexpected error loading model",
                model_name=self.model_name,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise ModelLoadError(f"Failed to load model '{self.model_name}': {e}") from e

    def _extract_model_info(self) -> ModelInfo:
        """Extract information from the loaded model.

        Returns:
            ModelInfo object with model details
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        # Count parameters
        num_params = None
        if hasattr(self._model, "parameters"):
            try:
                num_params = sum(p.numel() for p in self._model.parameters())
            except Exception as e:
                logger.warning("Failed to count model parameters", error=str(e))

        # Get vocabulary size
        vocab_size = None
        if hasattr(self._model, "tokenizer") and hasattr(
            self._model.tokenizer, "vocab_size"
        ):
            try:
                vocab_size = self._model.tokenizer.vocab_size
            except Exception as e:
                logger.warning("Failed to get vocabulary size", error=str(e))

        # Get expected sample rate
        sample_rate = 16000  # Default for Parakeet
        if hasattr(self._model, "cfg") and hasattr(self._model.cfg, "sample_rate"):
            try:
                sample_rate = self._model.cfg.sample_rate
            except Exception as e:
                logger.warning("Failed to get sample rate from config", error=str(e))

        return ModelInfo(
            model_name=self.model_name,
            device=self.device_str,
            num_params=num_params,
            vocab_size=vocab_size,
            sample_rate=sample_rate,
        )

    def _warmup(self) -> None:
        """Perform warm-up inference with dummy audio.

        This ensures that model is fully loaded and optimized before first real inference.
        Reduces latency for the first actual inference request.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        logger.info("Performing model warm-up")

        try:
            # Create dummy audio: 1 second of silence at 16kHz
            sample_rate = self._model_info.sample_rate if self._model_info else 16000
            dummy_audio = np.zeros(sample_rate, dtype=np.float32)

            # Convert to list (NeMo expects list of audio arrays for batch processing)
            dummy_batch = [dummy_audio]

            # Run inference
            timer = Timer()
            timer.start()

            with torch.no_grad():
                # NeMo models use .transcribe() method
                _ = self._model.transcribe(dummy_batch)

            warmup_time = timer.stop()

            logger.info(
                "Model warm-up complete",
                warmup_time_s=round(warmup_time, 2),
            )

        except Exception as e:
            # Warm-up failure is not critical, just log a warning
            logger.warning(
                "Model warm-up failed (non-critical)",
                error=str(e),
                error_type=type(e).__name__,
            )

    def get_model(self) -> NeMoASRModel:
        """Get the loaded model instance.

        Returns:
            Loaded NeMo ASR model

        Raises:
            RuntimeError: If model has not been loaded yet
        """
        if self._model is None:
            raise RuntimeError(
                "Model not loaded. Call load() first or use the loader as a context manager."
            )
        return self._model

    def get_model_info(self) -> ModelInfo:
        """Get information about the loaded model.

        Returns:
            ModelInfo object

        Raises:
            RuntimeError: If model has not been loaded yet
        """
        if self._model_info is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model_info

    def unload(self) -> None:
        """Unload the model and free memory."""
        if self._model is not None:
            logger.info("Unloading model", model_name=self.model_name)

            # Delete model
            del self._model
            self._model = None
            self._model_info = None

            # Clear CUDA cache if using GPU
            if self.device_str == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Model unloaded successfully")

    def __enter__(self) -> "ParakeetModelLoader":
        """Context manager entry: load the model.

        Returns:
            Self instance with loaded model
        """
        self.load()
        return self

    def __exit__(self, *args: Any) -> None:
        """Context manager exit: unload the model.

        Args:
            *args: Exception information (if any)
        """
        self.unload()

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded.

        Returns:
            True if model is loaded, False otherwise
        """
        return self._model is not None
