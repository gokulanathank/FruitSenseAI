"""
FruitSense AI - API Middleware Package

This package provides middleware components for the FastAPI server,
including logging, authentication, rate limiting, and request tracking.
"""

from app.api.middleware.logger import (
    LoggingMiddleware,
    RequestLogger,
    ResponseLogger,
    RequestContext,
)

__all__ = [
    "LoggingMiddleware",
    "RequestLogger",
    "ResponseLogger",
    "RequestContext",
]

__version__ = "1.0.0"



