"""Shared pytest fixtures for all tests."""

import pytest
import numpy as np
from pathlib import Path

from rtt.config.settings import Settings, reset_settings


@pytest.fixture(autouse=True)
def reset_settings_fixture():
    """Reset settings before each test."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings with safe defaults."""
    return Settings(
        host="127.0.0.1",
        port=8000,
        log_level="DEBUG",
        model_name="nvidia/parakeet-tdt-0.6b",
        device="cpu",  # Use CPU for tests
        sample_rate=16000,
        max_buffer_s=5.0,
        window_s=1.0,
        tick_interval_ms=100,
        stability_k=3,
        vad_silence_ms=500,
        max_concurrent_sessions=1,
    )


@pytest.fixture
def sample_audio_16khz() -> np.ndarray:
    """Generate sample 16kHz audio (1 second of sine wave)."""
    sample_rate = 16000
    duration = 1.0
    frequency = 440.0  # A4 note

    t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
    audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)

    return audio


@pytest.fixture
def sample_audio_chunk() -> np.ndarray:
    """Generate small audio chunk (100ms of audio)."""
    sample_rate = 16000
    duration = 0.1  # 100ms
    frequency = 440.0

    t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
    audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)

    return audio


@pytest.fixture
def silence_audio() -> np.ndarray:
    """Generate silence (1 second)."""
    sample_rate = 16000
    duration = 1.0

    return np.zeros(int(sample_rate * duration), dtype=np.float32)
