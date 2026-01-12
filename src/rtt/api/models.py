"""Pydantic models for API request/response messages."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class AudioEncoding(str, Enum):
    """Supported audio encoding formats."""

    PCM_F32LE = "pcm_f32le"


class AudioConfig(BaseModel):
    """Audio stream configuration."""

    encoding: AudioEncoding = Field(
        default=AudioEncoding.PCM_F32LE,
        description="Audio encoding format",
    )
    sample_rate_hz: int = Field(
        default=16000,
        ge=8000,
        le=48000,
        description="Audio sample rate in Hz",
    )
    channels: int = Field(
        default=1,
        ge=1,
        le=2,
        description="Number of audio channels (mono=1, stereo=2)",
    )


class StartMessage(BaseModel):
    """Initial message from client to start transcription session."""

    type: Literal["start"] = "start"
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Unique session identifier from client",
    )
    audio: AudioConfig = Field(
        default_factory=AudioConfig,
        description="Audio stream configuration",
    )


class ReadyMessage(BaseModel):
    """Server response indicating ready to receive audio."""

    type: Literal["ready"] = "ready"
    session_id: str = Field(..., description="Session identifier")
    message: str = Field(
        default="Ready to receive audio",
        description="Human-readable status message",
    )


class PartialTranscript(BaseModel):
    """Partial transcription result with stabilized and unstable text."""

    type: Literal["partial"] = "partial"
    session_id: str = Field(..., description="Session identifier")
    text: str = Field(
        default="",
        description="Stabilized/committed text",
    )
    unstable: str = Field(
        default="",
        description="Unstable hypothesis text that may change",
    )
    timestamp_ms: int = Field(
        ...,
        ge=0,
        description="Timestamp in milliseconds since session start",
    )


class FinalTranscript(BaseModel):
    """Final transcription result for a completed utterance."""

    type: Literal["final"] = "final"
    session_id: str = Field(..., description="Session identifier")
    text: str = Field(
        ...,
        description="Complete finalized transcription",
    )
    timestamp_ms: int = Field(
        ...,
        ge=0,
        description="Timestamp in milliseconds since session start",
    )


class ErrorMessage(BaseModel):
    """Error message from server."""

    type: Literal["error"] = "error"
    session_id: str | None = Field(
        default=None,
        description="Session identifier if available",
    )
    error: str = Field(..., description="Error type/code")
    message: str = Field(..., description="Human-readable error message")
    details: dict[str, str] | None = Field(
        default=None,
        description="Additional error details",
    )
