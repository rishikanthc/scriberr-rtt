"""Application settings using Pydantic BaseSettings for environment variable management."""

from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="RTT_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server Configuration
    host: str = Field(default="0.0.0.0", description="Server bind address")
    port: int = Field(default=8000, ge=1, le=65535, description="Server port")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )

    # Model Configuration
    model_name: str = Field(
        default="nvidia/parakeet-tdt-0.6b",
        description="Parakeet model checkpoint name",
    )
    device: str = Field(default="cuda", description="Device for inference (cuda or cpu)")
    cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "rtt",
        description="Model cache directory",
    )

    # Audio Configuration
    sample_rate: int = Field(default=16000, ge=8000, le=48000, description="Audio sample rate in Hz")
    max_buffer_s: float = Field(
        default=10.0, ge=1.0, le=60.0, description="Maximum ring buffer size in seconds"
    )
    window_s: float = Field(
        default=8.0, ge=0.5, le=30.0, description="Inference window size in seconds"
    )
    decode_window_s: float = Field(
        default=8.0, ge=2.0, le=30.0, description="Decode window size for timestamp-based stabilization in seconds"
    )

    # Transcription Configuration
    tick_interval_ms: int = Field(
        default=150, ge=10, le=1000, description="Tick loop interval in milliseconds"
    )
    stability_k: int = Field(
        default=1, ge=1, le=10, description="Number of ticks for token stabilization (deprecated, use timestamp-based)"
    )
    vad_silence_ms: int = Field(
        default=500, ge=100, le=5000, description="Silence threshold for finalization in milliseconds"
    )

    # Sample-Position-Based Stabilization Configuration
    commit_horizon_ms: int = Field(
        default=450, ge=100, le=2000, description="Commit horizon in milliseconds for sample-position-based stabilization"
    )
    edge_margin_ms: int = Field(
        default=120, ge=0, le=500, description="Edge margin to prevent committing words too close to window boundary"
    )
    tail_pad_ms: int = Field(
        default=200, ge=0, le=1000, description="Tail padding before finalization in milliseconds"
    )

    # Performance Configuration
    max_concurrent_sessions: int = Field(
        default=1, ge=1, le=100, description="Maximum number of concurrent sessions"
    )

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        """Validate and normalize device string."""
        v = v.lower()
        if v not in {"cuda", "cpu"}:
            raise ValueError(f"Device must be 'cuda' or 'cpu', got '{v}'")

        # Check CUDA availability
        if v == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA device requested but CUDA is not available. "
                "Please use 'cpu' or install CUDA support."
            )

        return v

    @field_validator("cache_dir")
    @classmethod
    def create_cache_dir(cls, v: Path) -> Path:
        """Ensure cache directory exists."""
        v.mkdir(parents=True, exist_ok=True)
        return v

    def get_device(self) -> torch.device:
        """Get torch device object."""
        return torch.device(self.device)

    def get_buffer_capacity_samples(self) -> int:
        """Calculate ring buffer capacity in samples."""
        return int(self.max_buffer_s * self.sample_rate)

    def get_window_samples(self) -> int:
        """Calculate inference window size in samples."""
        return int(self.window_s * self.sample_rate)

    def get_tick_interval_s(self) -> float:
        """Get tick interval in seconds."""
        return self.tick_interval_ms / 1000.0


# Global settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset global settings (useful for testing)."""
    global _settings
    _settings = None
