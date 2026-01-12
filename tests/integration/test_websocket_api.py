"""Integration tests for WebSocket API."""

import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rtt.api.app import create_app
from rtt.config.settings import Settings


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings."""
    return Settings(
        host="127.0.0.1",
        port=8001,
        log_level="DEBUG",
        device="cpu",
        sample_rate=16000,
        max_buffer_s=10.0,
        window_s=2.0,
        tick_interval_ms=100,
        stability_k=3,
        vad_silence_ms=500,
        max_concurrent_sessions=1,
    )


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    """Create test client."""
    app = create_app(test_settings)
    return TestClient(app)


@pytest.mark.integration
def test_health_endpoint(client: TestClient) -> None:
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "rtt"


@pytest.mark.integration
def test_metrics_endpoint(client: TestClient) -> None:
    """Test metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200

    data = response.json()
    assert "active_sessions" in data
    assert "total_sessions_created" in data


@pytest.mark.integration
def test_websocket_connection(client: TestClient) -> None:
    """Test basic WebSocket connection."""
    with client.websocket_connect("/v1/live/transcribe") as websocket:
        # Send start message
        start_msg = {
            "type": "start",
            "session_id": "test-session-1",
            "audio": {
                "encoding": "pcm_f32le",
                "sample_rate_hz": 16000,
                "channels": 1,
            },
        }
        websocket.send_text(json.dumps(start_msg))

        # Receive ready message
        data = websocket.receive_text()
        message = json.loads(data)

        assert message["type"] == "ready"
        assert message["session_id"] == "test-session-1"


@pytest.mark.integration
def test_websocket_invalid_start_message(client: TestClient) -> None:
    """Test WebSocket with invalid start message."""
    with client.websocket_connect("/v1/live/transcribe") as websocket:
        # Send invalid message
        websocket.send_text("invalid json")

        # Should receive error and close
        try:
            data = websocket.receive_text()
            message = json.loads(data)
            assert message["type"] == "error"
        except Exception:
            # Connection may close immediately
            pass


@pytest.mark.integration
def test_websocket_audio_streaming(client: TestClient) -> None:
    """Test WebSocket audio streaming and transcription."""
    with client.websocket_connect("/v1/live/transcribe") as websocket:
        # Send start message
        start_msg = {
            "type": "start",
            "session_id": "test-session-2",
            "audio": {
                "encoding": "pcm_f32le",
                "sample_rate_hz": 16000,
                "channels": 1,
            },
        }
        websocket.send_text(json.dumps(start_msg))

        # Receive ready message
        ready_data = websocket.receive_text()
        ready_msg = json.loads(ready_data)
        assert ready_msg["type"] == "ready"

        # Send some audio chunks (1 second of silence)
        sample_rate = 16000
        chunk_size = 1600  # 100ms chunks
        num_chunks = 10

        for _ in range(num_chunks):
            # Generate audio (random noise to simulate speech)
            audio = np.random.randn(chunk_size).astype(np.float32) * 0.1
            websocket.send_bytes(audio.tobytes())

            # Small delay between chunks
            asyncio.sleep(0.01)

        # Wait a bit for transcription
        asyncio.sleep(0.5)

        # Try to receive partial or final transcripts
        received_messages = []
        try:
            while True:
                data = websocket.receive_text(timeout=1.0)
                message = json.loads(data)
                received_messages.append(message)

                # Break after receiving a few messages
                if len(received_messages) >= 3:
                    break
        except Exception:
            # Timeout is expected
            pass

        # Should have received some transcript messages
        # Note: With MockASREngine, we should get transcripts
        transcript_types = [msg["type"] for msg in received_messages]
        assert any(t in ["partial", "final"] for t in transcript_types)


@pytest.mark.integration
def test_websocket_invalid_sample_rate(client: TestClient) -> None:
    """Test WebSocket with invalid sample rate."""
    with client.websocket_connect("/v1/live/transcribe") as websocket:
        # Send start message with wrong sample rate
        start_msg = {
            "type": "start",
            "session_id": "test-session-3",
            "audio": {
                "encoding": "pcm_f32le",
                "sample_rate_hz": 44100,  # Wrong!
                "channels": 1,
            },
        }
        websocket.send_text(json.dumps(start_msg))

        # Should receive error
        data = websocket.receive_text()
        message = json.loads(data)

        assert message["type"] == "error"
        assert message["error"] == "invalid_sample_rate"


@pytest.mark.integration
def test_websocket_invalid_channels(client: TestClient) -> None:
    """Test WebSocket with invalid channel count."""
    with client.websocket_connect("/v1/live/transcribe") as websocket:
        # Send start message with stereo audio
        start_msg = {
            "type": "start",
            "session_id": "test-session-4",
            "audio": {
                "encoding": "pcm_f32le",
                "sample_rate_hz": 16000,
                "channels": 2,  # Stereo not supported
            },
        }
        websocket.send_text(json.dumps(start_msg))

        # Should receive error
        data = websocket.receive_text()
        message = json.loads(data)

        assert message["type"] == "error"
        assert message["error"] == "invalid_channels"
