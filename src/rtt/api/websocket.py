"""WebSocket handler for real-time transcription."""

import asyncio
import json
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..config.logging_config import get_logger
from ..core.session_manager import SessionManager
from .models import (
    ErrorMessage,
    FinalTranscript,
    PartialTranscript,
    ReadyMessage,
    StartMessage,
)

logger = get_logger(__name__)


class WebSocketTranscriptionHandler:
    """Handles WebSocket connections for real-time transcription.

    Protocol:
    1. Client connects and sends StartMessage
    2. Server responds with ReadyMessage
    3. Client streams binary audio frames (PCM float32 LE)
    4. Server sends PartialTranscript and FinalTranscript messages
    5. Either side can close connection
    """

    def __init__(self, session_manager: SessionManager) -> None:
        """Initialize WebSocket handler.

        Args:
            session_manager: SessionManager instance
        """
        self.session_manager = session_manager

    async def handle_connection(self, websocket: WebSocket) -> None:
        """Handle a WebSocket connection lifecycle.

        Args:
            websocket: WebSocket connection
        """
        await websocket.accept()

        session_id: str | None = None
        client_info = f"{websocket.client.host}:{websocket.client.port}"

        logger.info("websocket_connected", client=client_info)

        try:
            # 1. Receive and validate start message
            start_data = await websocket.receive_text()

            try:
                start_msg = StartMessage.model_validate_json(start_data)
                session_id = start_msg.session_id
            except ValidationError as e:
                error_msg = ErrorMessage(
                    error="validation_error",
                    message="Invalid start message format",
                    details={"errors": str(e)},
                )
                await websocket.send_text(error_msg.model_dump_json())
                await websocket.close(code=1003)
                return

            logger.info(
                "start_message_received",
                session_id=session_id,
                client=client_info,
                audio_config=start_msg.audio.model_dump(),
            )

            # Validate audio configuration
            if start_msg.audio.sample_rate_hz != self.session_manager.settings.sample_rate:
                error_msg = ErrorMessage(
                    session_id=session_id,
                    error="invalid_sample_rate",
                    message=(
                        f"Expected sample rate {self.session_manager.settings.sample_rate}Hz, "
                        f"got {start_msg.audio.sample_rate_hz}Hz"
                    ),
                )
                await websocket.send_text(error_msg.model_dump_json())
                await websocket.close(code=1003)
                return

            if start_msg.audio.channels != 1:
                error_msg = ErrorMessage(
                    session_id=session_id,
                    error="invalid_channels",
                    message=f"Only mono (1 channel) supported, got {start_msg.audio.channels}",
                )
                await websocket.send_text(error_msg.model_dump_json())
                await websocket.close(code=1003)
                return

            # 2. Create session with callbacks
            message_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            def on_partial(text: str, unstable: str, timestamp_ms: int) -> None:
                """Callback for partial transcripts."""
                partial = PartialTranscript(
                    session_id=session_id,  # type: ignore
                    text=text,
                    unstable=unstable,
                    timestamp_ms=timestamp_ms,
                )
                try:
                    message_queue.put_nowait(partial.model_dump())
                except asyncio.QueueFull:
                    logger.warning("message_queue_full", session_id=session_id)

            def on_final(text: str, timestamp_ms: int) -> None:
                """Callback for final transcripts."""
                final = FinalTranscript(
                    session_id=session_id,  # type: ignore
                    text=text,
                    timestamp_ms=timestamp_ms,
                )
                try:
                    message_queue.put_nowait(final.model_dump())
                except asyncio.QueueFull:
                    logger.warning("message_queue_full", session_id=session_id)

            # Create session using the real SessionManager
            from ..core.events import TranscriptEvent

            def event_callback(event: TranscriptEvent) -> None:
                """Convert SessionManager events to WebSocket messages."""
                if event.delta.is_final:
                    # Final transcript
                    on_final(event.delta.get_full_text(), int(event.timestamp_ms))
                else:
                    # Partial transcript
                    committed = event.delta.get_committed_text()
                    unstable = " ".join(event.delta.unstable_tokens)
                    on_partial(committed, unstable, int(event.timestamp_ms))

            # Register callback
            self.session_manager.register_callback(event_callback)

            # Create session in the session manager
            actual_session_id = await self.session_manager.create_session()
            logger.info("real_session_created", session_id=actual_session_id)

            # 3. Send ready message
            ready_msg = ReadyMessage(session_id=session_id)
            await websocket.send_text(ready_msg.model_dump_json())

            logger.info("session_ready", session_id=session_id)

            # 4. Start audio receiver and message sender tasks
            receive_task = asyncio.create_task(
                self._receive_audio(websocket, actual_session_id, session_id)
            )
            send_task = asyncio.create_task(
                self._send_messages(websocket, message_queue, session_id)
            )

            # Wait for either task to complete
            done, pending = await asyncio.wait(
                [receive_task, send_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Check for errors
            for task in done:
                if task.exception():
                    logger.error(
                        "websocket_task_error",
                        session_id=session_id,
                        error=str(task.exception()),
                        exc_info=task.exception(),
                    )

        except WebSocketDisconnect:
            logger.info("websocket_disconnected", session_id=session_id, client=client_info)

        except Exception as e:
            logger.error(
                "websocket_error",
                session_id=session_id,
                error=str(e),
                exc_info=True,
            )

            try:
                error_msg = ErrorMessage(
                    session_id=session_id,
                    error="internal_error",
                    message="Internal server error",
                )
                await websocket.send_text(error_msg.model_dump_json())
            except Exception:
                pass

        finally:
            # Cleanup session
            if session_id:
                try:
                    await self.session_manager.cleanup_session(actual_session_id)
                except Exception as e:
                    logger.error(
                        "session_cleanup_error",
                        session_id=session_id,
                        error=str(e),
                    )

            logger.info("websocket_closed", session_id=session_id, client=client_info)

    async def _receive_audio(
        self,
        websocket: WebSocket,
        actual_session_id: str,
        session_id: str,
    ) -> None:
        """Receive audio frames from client.

        Args:
            websocket: WebSocket connection
            actual_session_id: Real session manager session ID
            session_id: Client-provided session identifier
        """
        try:
            while True:
                # Receive binary audio data
                audio_bytes = await websocket.receive_bytes()

                # Convert bytes to numpy array (float32 PCM)
                audio_array = np.frombuffer(audio_bytes, dtype=np.float32)

                # Add to session via SessionManager
                await self.session_manager.on_audio_chunk(actual_session_id, audio_array)

                logger.debug(
                    "audio_received",
                    session_id=session_id,
                    bytes=len(audio_bytes),
                    samples=len(audio_array),
                )

        except WebSocketDisconnect:
            logger.info("audio_stream_ended", session_id=session_id)
            raise

    async def _send_messages(
        self,
        websocket: WebSocket,
        queue: asyncio.Queue[dict[str, Any]],
        session_id: str,
    ) -> None:
        """Send transcript messages to client.

        Args:
            websocket: WebSocket connection
            queue: Message queue
            session_id: Session identifier
        """
        try:
            while True:
                # Get message from queue
                message = await queue.get()

                # Send as JSON
                await websocket.send_text(json.dumps(message))

                logger.debug(
                    "message_sent",
                    session_id=session_id,
                    type=message.get("type"),
                )

        except WebSocketDisconnect:
            logger.info("message_stream_ended", session_id=session_id)
            raise
