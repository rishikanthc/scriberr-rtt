"""FastAPI application factory."""

from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from ..config.logging_config import get_logger
from ..config.settings import Settings, get_settings
from ..core.session_manager import SessionManager
from ..core.timestamp_stabilizer import TimestampStabilizer
from ..core.vad import VoiceActivityDetector
from ..engines.asr import ASREngine
from .routes import router
from .websocket import WebSocketTranscriptionHandler

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure FastAPI application.

    Args:
        settings: Optional settings instance (uses global if not provided)

    Returns:
        Configured FastAPI application
    """
    if settings is None:
        settings = get_settings()

    app = FastAPI(
        title="Real-Time Transcription Service",
        description="WebSocket API for real-time audio transcription using Parakeet TDT",
        version="0.1.0",
    )

    # Initialize ASR engine with real Parakeet model
    asr_engine = ASREngine(settings)

    # Initialize VAD engine
    vad_engine = VoiceActivityDetector(
        sample_rate=settings.sample_rate,
        silence_threshold_ms=settings.vad_silence_ms,
    )

    # Initialize timestamp-based stabilizer with sample-position tracking
    stabilizer = TimestampStabilizer(
        commit_horizon_ms=settings.commit_horizon_ms,
        edge_margin_ms=settings.edge_margin_ms,
        sample_rate=settings.sample_rate,
    )

    # Initialize session manager with all components
    session_manager = SessionManager(
        settings=settings,
        asr_engine=asr_engine,
        vad_engine=vad_engine,
        stabilizer=stabilizer,
    )

    # Initialize WebSocket handler
    ws_handler = WebSocketTranscriptionHandler(session_manager)

    # Include HTTP routes
    app.include_router(router)

    # WebSocket endpoint
    @app.websocket("/v1/live/transcribe")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        """WebSocket endpoint for real-time transcription."""
        await ws_handler.handle_connection(websocket)

    # Mount static files for demo client
    static_dir = Path(__file__).parent.parent.parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        logger.info("static_files_mounted", directory=str(static_dir))

        # Serve index.html at root
        from fastapi.responses import FileResponse

        @app.get("/")
        async def root() -> FileResponse:
            """Serve demo client at root."""
            index_path = static_dir / "index.html"
            return FileResponse(index_path)
    else:
        logger.warning("static_directory_not_found", directory=str(static_dir))

        @app.get("/")
        async def root() -> dict[str, str]:
            """Root endpoint when static files not found."""
            return {"message": "Static files not found. Demo client unavailable."}

    # Startup event
    @app.on_event("startup")
    async def startup() -> None:
        """Initialize application on startup."""
        logger.info(
            "app_starting",
            model_name=settings.model_name,
            device=settings.device,
            sample_rate=settings.sample_rate,
        )

        # Initialize ASR engine (loads Parakeet model)
        await asr_engine.initialize()

        # Load VAD model
        await vad_engine.load_model()

        logger.info("app_ready", message="RTT pipeline ready with real Parakeet TDT model")

    # Shutdown event
    @app.on_event("shutdown")
    async def shutdown() -> None:
        """Cleanup on shutdown."""
        logger.info("app_shutting_down")

        # Shutdown ASR engine
        await asr_engine.shutdown()

        logger.info("app_shutdown_complete")

    return app
