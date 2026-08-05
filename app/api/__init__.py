"""
FruitSense AI - API Package

This package provides the FastAPI server and routes for the FruitSense AI system.
"""

from app.api.server import create_app, app, get_app, set_app_state

__all__ = [
    "create_app",
    "app",
    "get_app",
    "set_app_state",
]

__version__ = "1.0.0"



