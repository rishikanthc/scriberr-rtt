"""Unit tests for model loader."""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from rtt.engines.model_loader import ParakeetModelLoader
from rtt.engines.types import ModelInfo
from rtt.utils.exceptions import ModelLoadError


@pytest.fixture
def mock_nemo_model():
    """Create a mock NeMo ASR model."""
    model = MagicMock()
    model.eval.return_value = model
    model.to.return_value = model
    model.requires_grad_ = MagicMock()

    # Mock transcribe method
    model.transcribe.return_value = ["test transcription"]

    # Mock tokenizer
    model.tokenizer = MagicMock()
    model.tokenizer.vocab_size = 1024

    # Mock config
    model.cfg = MagicMock()
    model.cfg.sample_rate = 16000

    # Mock parameters for counting
    param1 = torch.zeros(100, 100)
    param2 = torch.zeros(50, 50)
    model.parameters.return_value = [param1, param2]

    return model


@pytest.fixture
def mock_nemo_asr(mock_nemo_model):
    """Mock the nemo.collections.asr module."""
    with patch("rtt.engines.model_loader.warnings"):
        mock_asr = MagicMock()
        mock_asr.models.EncDecRNNTBPEModel.from_pretrained.return_value = mock_nemo_model
        mock_asr.models.ASRModel.from_pretrained.return_value = mock_nemo_model
        yield mock_asr


class TestParakeetModelLoader:
    """Tests for ParakeetModelLoader class."""

    def test_init_cuda_available(self):
        """Test initialization with CUDA available."""
        with patch("torch.cuda.is_available", return_value=True):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cuda",
            )

            assert loader.model_name == "nvidia/parakeet-tdt-0.6b"
            assert loader.device_str == "cuda"
            assert loader.device == torch.device("cuda")
            assert not loader.is_loaded

    def test_init_cuda_not_available_fallback(self):
        """Test initialization falls back to CPU when CUDA unavailable."""
        with patch("torch.cuda.is_available", return_value=False):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cuda",
            )

            assert loader.device_str == "cpu"
            assert loader.device == torch.device("cpu")

    def test_init_cpu(self):
        """Test initialization with CPU device."""
        loader = ParakeetModelLoader(
            model_name="nvidia/parakeet-tdt-0.6b",
            device="cpu",
        )

        assert loader.device_str == "cpu"
        assert loader.device == torch.device("cpu")

    def test_init_invalid_device(self):
        """Test initialization with invalid device raises error."""
        with pytest.raises(ValueError, match="Device must be 'cuda' or 'cpu'"):
            ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="invalid",
            )

    def test_init_with_cache_dir(self):
        """Test initialization with custom cache directory."""
        cache_dir = Path("/tmp/test_cache")
        loader = ParakeetModelLoader(
            model_name="nvidia/parakeet-tdt-0.6b",
            device="cpu",
            cache_dir=cache_dir,
        )

        assert loader.cache_dir == cache_dir

    def test_load_success(self, mock_nemo_asr, mock_nemo_model):
        """Test successful model loading."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            model = loader.load()

            assert model is mock_nemo_model
            assert loader.is_loaded
            mock_nemo_model.eval.assert_called_once()
            mock_nemo_model.to.assert_called()
            mock_nemo_model.requires_grad_.assert_called_once_with(False)

    def test_load_already_loaded(self, mock_nemo_asr, mock_nemo_model):
        """Test loading when model is already loaded returns cached instance."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            model1 = loader.load()
            model2 = loader.load()

            assert model1 is model2
            # from_pretrained should only be called once
            mock_nemo_asr.models.EncDecRNNTBPEModel.from_pretrained.assert_called_once()

    def test_load_import_error(self):
        """Test load fails gracefully when NeMo is not installed."""
        with patch(
            "rtt.engines.model_loader.nemo_asr",
            side_effect=ImportError("nemo not found"),
        ):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            with pytest.raises(ModelLoadError, match="Failed to import NeMo ASR module"):
                loader.load()

    def test_load_fallback_to_asr_model(self, mock_nemo_asr):
        """Test fallback to ASRModel when EncDecRNNTBPEModel fails."""
        # Make EncDecRNNTBPEModel fail
        mock_nemo_asr.models.EncDecRNNTBPEModel.from_pretrained.side_effect = Exception(
            "EncDecRNNTBPEModel failed"
        )

        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            model = loader.load()

            # Should have tried ASRModel
            mock_nemo_asr.models.ASRModel.from_pretrained.assert_called_once()
            assert loader.is_loaded

    def test_load_both_loaders_fail(self, mock_nemo_asr):
        """Test load fails when both EncDecRNNTBPEModel and ASRModel fail."""
        mock_nemo_asr.models.EncDecRNNTBPEModel.from_pretrained.side_effect = Exception(
            "EncDecRNNTBPEModel failed"
        )
        mock_nemo_asr.models.ASRModel.from_pretrained.side_effect = Exception(
            "ASRModel failed"
        )

        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            with pytest.raises(ModelLoadError, match="Failed to load model"):
                loader.load()

    def test_warmup_success(self, mock_nemo_asr, mock_nemo_model):
        """Test model warm-up runs successfully."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            loader.load()

            # Warm-up should have called transcribe at least once
            # (once during warm-up, possibly more)
            assert mock_nemo_model.transcribe.call_count >= 1

    def test_warmup_failure_non_critical(self, mock_nemo_asr, mock_nemo_model):
        """Test warm-up failure doesn't prevent model loading."""
        # Make transcribe fail during warm-up
        mock_nemo_model.transcribe.side_effect = [
            Exception("warmup failed"),  # First call (warmup)
            ["success"],  # Subsequent calls succeed
        ]

        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            # Should not raise even though warmup failed
            model = loader.load()
            assert model is mock_nemo_model

    def test_get_model_info(self, mock_nemo_asr, mock_nemo_model):
        """Test getting model information."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            loader.load()
            info = loader.get_model_info()

            assert isinstance(info, ModelInfo)
            assert info.model_name == "nvidia/parakeet-tdt-0.6b"
            assert info.device == "cpu"
            assert info.num_params == 12500  # 100*100 + 50*50
            assert info.vocab_size == 1024
            assert info.sample_rate == 16000

    def test_get_model_info_not_loaded(self):
        """Test getting model info before loading raises error."""
        loader = ParakeetModelLoader(
            model_name="nvidia/parakeet-tdt-0.6b",
            device="cpu",
        )

        with pytest.raises(RuntimeError, match="Model not loaded"):
            loader.get_model_info()

    def test_get_model(self, mock_nemo_asr, mock_nemo_model):
        """Test getting model instance."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            loader.load()
            model = loader.get_model()

            assert model is mock_nemo_model

    def test_get_model_not_loaded(self):
        """Test getting model before loading raises error."""
        loader = ParakeetModelLoader(
            model_name="nvidia/parakeet-tdt-0.6b",
            device="cpu",
        )

        with pytest.raises(RuntimeError, match="Model not loaded"):
            loader.get_model()

    def test_unload(self, mock_nemo_asr, mock_nemo_model):
        """Test unloading model."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            with patch("torch.cuda.empty_cache") as mock_empty_cache:
                loader = ParakeetModelLoader(
                    model_name="nvidia/parakeet-tdt-0.6b",
                    device="cpu",
                )

                loader.load()
                assert loader.is_loaded

                loader.unload()

                assert not loader.is_loaded
                # CUDA cache should not be cleared for CPU
                mock_empty_cache.assert_not_called()

    def test_unload_cuda(self, mock_nemo_asr, mock_nemo_model):
        """Test unloading model on CUDA clears cache."""
        with patch("torch.cuda.is_available", return_value=True):
            with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
                with patch("torch.cuda.empty_cache") as mock_empty_cache:
                    loader = ParakeetModelLoader(
                        model_name="nvidia/parakeet-tdt-0.6b",
                        device="cuda",
                    )

                    loader.load()
                    loader.unload()

                    # CUDA cache should be cleared
                    mock_empty_cache.assert_called_once()

    def test_context_manager(self, mock_nemo_asr, mock_nemo_model):
        """Test using loader as context manager."""
        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            with loader as ctx_loader:
                assert ctx_loader is loader
                assert ctx_loader.is_loaded
                model = ctx_loader.get_model()
                assert model is mock_nemo_model

            # Should be unloaded after context exit
            assert not loader.is_loaded

    def test_extract_model_info_missing_attributes(self, mock_nemo_asr):
        """Test extracting model info when some attributes are missing."""
        # Create a minimal mock with missing attributes
        minimal_model = MagicMock()
        minimal_model.eval.return_value = minimal_model
        minimal_model.to.return_value = minimal_model
        minimal_model.requires_grad_ = MagicMock()
        minimal_model.transcribe.return_value = ["test"]

        # Remove optional attributes
        del minimal_model.tokenizer
        del minimal_model.cfg
        minimal_model.parameters.side_effect = Exception("no parameters")

        mock_nemo_asr.models.EncDecRNNTBPEModel.from_pretrained.return_value = (
            minimal_model
        )

        with patch("rtt.engines.model_loader.nemo_asr", mock_nemo_asr):
            loader = ParakeetModelLoader(
                model_name="nvidia/parakeet-tdt-0.6b",
                device="cpu",
            )

            loader.load()
            info = loader.get_model_info()

            # Should have defaults for missing attributes
            assert info.model_name == "nvidia/parakeet-tdt-0.6b"
            assert info.device == "cpu"
            assert info.num_params is None
            assert info.vocab_size is None
            assert info.sample_rate == 16000  # Default
