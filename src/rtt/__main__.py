"""Main entry point for the RTT service."""

import sys

import uvicorn

from .api.app import create_app
from .config.logging_config import configure_logging
from .config.settings import get_settings


def main() -> None:
    """Start the RTT service."""
    # Load settings
    settings = get_settings()

    # Configure logging
    configure_logging(settings.log_level)

    # Create FastAPI app
    app = create_app(settings)

    # Run uvicorn server
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=True,
    )


if __name__ == "__main__":
    sys.exit(main())
