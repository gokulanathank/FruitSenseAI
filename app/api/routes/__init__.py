"""
FruitSense AI - API Routes Package

This package provides all API route handlers for the FruitSense AI system.
"""

from app.api.routes import health, analyze, detect, report

__all__ = [
    "health",
    "analyze",
    "detect",
    "report",
]

__version__ = "1.0.0"



